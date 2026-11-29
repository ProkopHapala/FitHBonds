#!/usr/bin/python3 -u
"""Canonical 2D interaction profiles for flexible-epair scenarios, per scan plane.

IMPORTANT (hard-won): the packed xyz scan contains TWO independent 2D scans — rotation about z
('z' in comment, x-y plane scan) and rotation about y ('y' in comment, x-z plane scan).
They MUST be gridded and plotted separately. Mixing them into one grid (as naive
parse_xyz_to_grid does) produces bogus wavy/ringing plots. The fit itself is per-sample and
unaffected by gridding — only plotting needs the plane structure.

Rows = scenarios: A rigid(x0) rigid eval | B rigid(x0) FLEX eval (ignorant) | C aware(x1) FLEX eval
Cols = [DFT reference, model, model-ref, mismatch vs rigid A], polar-native imshow.
"""
import sys, os, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from pyBall import FitREQ as fit
from fitreq_backend import FitReqSession, compute_fit_weights, ev2kcal
from linear_fit import linear_solve

HERE    = os.path.dirname(os.path.abspath(__file__))
XYZ     = os.path.join(HERE, 'wb97m_input', 'H2O-D1_H2O-A1.xyz')
DOF     = os.path.join(HERE, 'dofSelection_H2O_MorseSR.dat')
OUTDIR  = os.path.join(HERE, 'out_flex')
os.makedirs(OUTDIR, exist_ok=True)

IBASIS, NPOW, RCUT = 2, 4, 4.0
KMORSE, LEPAIRS    = 1.7, 1.5
KT_KCAL            = 5.0
NOUTER             = 3
# ARTIFICIALLY SOFT (~10x less than production) — qualitative shape-deformation experiment:
# how epair relaxation deforms the interaction curves when springs are very soft
SCAN               = [(2.0, 2.0), (1.0, 1.0), (1.0, 0.5), (0.5, 0.5)]
FOCUS              = (1.0, 1.0)

def parse_scan_planes(fname):
    """Parse scan comments: per-sample plane ('y'/'z'), distance x0, angle. Returns dict per plane:
    {'angles': sorted unique, 'distances': sorted unique, 'idx': int array [nang, ndist] of sample indices (-1=missing)}"""
    hdr_re = re.compile(r"x0\s+([0-9.]+)\s+([yz])\s+(-?[0-9.]+)")
    planes = {'y': {'samp': []}, 'z': {'samp': []}}
    with open(fname) as f:
        isamp = -1
        for line in f:
            if not line.startswith('#'): continue
            m = hdr_re.search(line)
            if not m: continue
            isamp += 1
            x0, plane, ang = float(m.group(1)), m.group(2), float(m.group(3))
            planes[plane]['samp'].append((isamp, x0, ang))
    out = {}
    for plane, d in planes.items():
        if not d['samp']: continue
        arr = d['samp']
        angles = np.array(sorted(set(a for _, _, a in arr)))
        dists  = np.array(sorted(set(x for _, x, _ in arr)))
        idx = np.full((len(angles), len(dists)), -1, dtype=int)
        amap = {a: i for i, a in enumerate(angles)}
        dmap = {x: i for i, x in enumerate(dists)}
        for isamp, x0, ang in arr:
            idx[amap[ang], dmap[x0]] = isamp
        out[plane] = {'angles': angles, 'distances': dists, 'idx': idx}
    return out

def solve_apply():
    ATWA, ATWb, sumWB2 = fit.buildNormalEqs_Epair()
    x = linear_solve(ATWA, ATWb)['x']
    mapping = fit.getPairFitsMapping()
    epair_types = set(t['ityp'] for t in session.get_present_types() if t['name'].startswith('E'))
    te_cols = {}
    for te, ta, col in mapping:
        et = te if te in epair_types else (ta if ta in epair_types else None)
        if et is None: continue
        te_cols.setdefault(et, []).append(col)
    tr = fit.typeREQs
    coefs_out = {}
    for te, cols in te_cols.items():
        coefs = np.zeros(NPOW)
        for c in cols: coefs += x[c:c+NPOW]
        coefs /= len(cols)
        v = list(tr[te]); v[:4] = coefs[:4]; tr[te] = v
        coefs_out[te] = coefs.copy()
    return coefs_out

def set_coefs(coefs):
    tr = fit.typeREQs
    for te, c in coefs.items():
        v = list(tr[te]); v[:4] = c[:4]; tr[te] = v

def eval_Es():
    _, Es, _ = fit.getEs(bOmp=False, bDOFtoTypes=False, bEs=True, bFs=False)
    return Es.copy()

def eval_Ebase():
    nsamp = len(session.Erefs_raw)
    return np.array([fit.evalSampleBaseAtoms(i) for i in range(nsamp)])

def to_grid(Es, plane):
    """Map per-sample energies to the plane's [angle, distance] grid."""
    G = np.full(plane['idx'].shape, np.nan)
    m = plane['idx'] >= 0
    G[m] = Es[plane['idx'][m]]
    return G

print("=== 2D interaction profiles per scan plane ===", flush=True)
planes = parse_scan_planes(XYZ)
for p, d in planes.items():
    print(f"  plane {p}: {len(d['angles'])} angles x {len(d['distances'])} distances = {(d['idx']>=0).sum()} samples", flush=True)

session = FitReqSession(XYZ, DOF)
fit.setEpairBasis(IBASIS, NPOW)
fit.setLinearEpairCutoff(RCUT)
fit.setGlobalParams(kMorse=KMORSE, Lepairs=LEPAIRS)
E_shifted = session.get_shifted_energies()
weights = compute_fit_weights(E_shifted, kT=KT_KCAL/ev2kcal); weights /= weights.max()
fit.setWeights(weights)
epair_types = sorted(t['ityp'] for t in session.get_present_types() if t['name'].startswith('E'))
Erefs = session.Erefs_raw   # per-sample reference energies in frame order

print("A) rigid fit ...", flush=True)
fit.clearEpairRelax()
for te in epair_types: fit.setEpairStiffness(te, 0.0, 0.0)
x0 = solve_apply()
EsA = eval_Es()
EbA = eval_Ebase()

results = {}
for kpar, kperp in SCAN:
    print(f"stiffness ({kpar:g},{kperp:g}) ...", flush=True)
    for te in epair_types: fit.setEpairStiffness(te, kpar, kperp)
    set_coefs(x0); fit.clearEpairRelax()
    fit.relaxEpairs(niter=20, dmax=0.3, tolF=1e-7)
    EsB = eval_Es()
    EbB = eval_Ebase()
    set_coefs(x0); fit.clearEpairRelax()
    for iout in range(NOUTER):
        fit.relaxEpairs(niter=20, dmax=0.3, tolF=1e-7)
        x1 = solve_apply()
    EsC = eval_Es()
    EbC = eval_Ebase()
    results[(kpar, kperp)] = {'EsB': EsB, 'EsC': EsC, 'EbB': EbB, 'EbC': EbC}
    print("  done", flush=True)

for te in epair_types: fit.setEpairStiffness(te, 0.0, 0.0)
fit.clearEpairRelax()

# =====================================================================================
# ESTABLISHED plotting pipeline — verbatim usage of pyBall/FitREQ.py functions exactly as
# tests/tFitREQ/opt_2D_2.py does:
#   marks/angle_data -> fit.slice_and_reshape -> fit.plot_Epanels_diff (bwr, vmin=Emin, vmax=-Emin)
#   fit.plotEWs(Erefs, Emodel, weights, Emin) 1D per-sample energy curves
# NO custom plotting, NO manual axis ranges — the established functions decide everything.
# Energies passed RAW in eV (plot_Epanels_diff/plotEWs apply kcal conversion internally).
# =====================================================================================
fit.plt = plt

# per-plane sample sequences in file order (plane blocks are contiguous in the scan file)
plane_seqs = {}
hdr_re = re.compile(r"x0\s+([0-9.]+)\s+([yz])\s+(-?[0-9.]+)")
with open(XYZ) as f:
    isamp = -1
    for line in f:
        if not line.startswith('#'): continue
        m = hdr_re.search(line)
        if not m: continue
        isamp += 1
        plane_seqs.setdefault(m.group(2), []).append((isamp, float(m.group(1)), float(m.group(3))))

def plane_angle_data(seq):
    """nxs row counts per angle in scan order — same structure mark_molecule_blocks produces."""
    nxs = []; nx = 0; prev = None
    for _, _, ang in seq:
        if prev is None: prev = ang
        if ang != prev:
            nxs.append(nx); nx = 0; prev = ang
        nx += 1
    nxs.append(nx)
    return nxs

EminRef  = float(np.min(Erefs))              # eV, global over all reference samples (as opt_2D_2.py)
EminPlot = EminRef * fit.ev2kcal             # plotEWs ylim input in kcal units (as opt_2D_2.py)

scenarios = [('A rigid(x0)', EsA), ('B ignorant flex', results[FOCUS]['EsB']), ('C aware flex', results[FOCUS]['EsC'])]

for pname, seq in plane_seqs.items():
    idx = np.array([s[0] for s in seq], dtype=int)
    nxs = plane_angle_data(seq)
    marks      = [(0, len(idx) - 1)]
    angle_data = [nxs]
    Eref_pl = Erefs[idx]
    w_pl    = weights[idx]

    # ---- 2D panels: columns = scenarios A/B/C, rows = ref/model/diff — EXACTLY plot_Epanels_diff ----
    Eplots_ref = fit.slice_and_reshape(Eref_pl, marks, angle_data)
    ref_dirs   = []
    Eplots_mod = []
    Erefs_list = []
    for lbl, Es in scenarios:
        Eplots_mod.append(fit.slice_and_reshape(Es[idx], marks, angle_data)[0])
        Erefs_list.append(Eplots_ref[0])
        ref_dirs.append(f'{pname}-scan {lbl}')
    fig = fit.plot_Epanels_diff(Eplots_mod, Erefs_list, ref_dirs, Emin=EminRef * fit.ev2kcal, bColorbar=True, bKcal=True)
    f1 = os.path.join(OUTDIR, f'panels_ABC_{pname}scan.png')
    fig.savefig(f1, dpi=150); plt.close(fig)
    print(f"  saved {f1}", flush=True)

    # stiffness comparison panels: columns = stiffnesses for B and C
    for sc, key in [('B', 'EsB'), ('C', 'EsC')]:
        Eplots_mod2, Erefs2, dirs2 = [], [], []
        for kpar, kperp in SCAN:
            Eplots_mod2.append(fit.slice_and_reshape(results[(kpar, kperp)][key][idx], marks, angle_data)[0])
            Erefs2.append(Eplots_ref[0])
            dirs2.append(f'{pname} {sc} k=({kpar:g},{kperp:g})')
        fig = fit.plot_Epanels_diff(Eplots_mod2, Erefs2, dirs2, Emin=EminRef * fit.ev2kcal, bColorbar=True, bKcal=True)
        f2 = os.path.join(OUTDIR, f'panels_stiffness_{sc}_{pname}scan.png')
        fig.savefig(f2, dpi=150); plt.close(fig)
        print(f"  saved {f2}", flush=True)

    # ---- 1D per-sample energy curves: reference vs each scenario — EXACTLY plotEWs ----
    for lbl, Es in scenarios:
        fit.plotEWs(Erefs=Eref_pl, Emodel=Es[idx], weights=w_pl, Emin=EminPlot)
        plt.title(f'{pname}-scan {lbl}')
        f3 = os.path.join(OUTDIR, f'plotEWs_{lbl.split()[0]}_{pname}scan.png')
        plt.savefig(f3, dpi=150); plt.close()
        print(f"  saved {f3}", flush=True)

    # ---- angular 1D stacked profiles — GUI tab 2 (_update_stacked_1d) verbatim port ----
    # established shifting: shift_grid() on reference, SAME shift applied to all grids, then kcal/mol
    from fitreq_backend import shift_grid, plot_stacked_profiles, plot_profile_comparison
    plane = planes[pname]
    a, d = plane['angles'], plane['distances']
    Gref_raw = to_grid(Erefs, plane)
    GRS, ref_shift = shift_grid(Gref_raw)                    # eV, reference shifted to asymptote≈0
    GRS_k = GRS * ev2kcal
    GA_k = (to_grid(EsA, plane) - ref_shift) * ev2kcal
    GB_k = (to_grid(results[FOCUS]['EsB'], plane) - ref_shift) * ev2kcal
    GC_k = (to_grid(results[FOCUS]['EsC'], plane) - ref_shift) * ev2kcal
    for lbl, Es, Eb in [('A_rigid', EsA, EbA), ('B_ignorant', results[FOCUS]['EsB'], results[FOCUS]['EbB']), ('C_aware', results[FOCUS]['EsC'], results[FOCUS]['EbC'])]:
        GM_k = (to_grid(Es, plane) - ref_shift) * ev2kcal
        Gb_k = (to_grid(Eb, plane) - ref_shift) * ev2kcal
        plot_stacked_profiles(a, d, GRS_k, GM_k, Gb_k, os.path.join(OUTDIR, f'stacked_{lbl}_{pname}scan.png'),
                              suptitle=f'{pname}-scan {lbl} stiffness ({FOCUS[0]:g},{FOCUS[1]:g})')
    # scenario comparison in ONE plot: reference + A rigid + B ignorant flex + C aware flex
    plot_profile_comparison(a, d, GRS_k, [(GA_k, 'A rigid', '#888888'), (GB_k, 'B ignorant flex', '#FF9800'), (GC_k, 'C aware flex', '#F44336')],
                            os.path.join(OUTDIR, f'compare_ABC_{pname}scan.png'),
                            suptitle=f'{pname}-scan stiffness ({FOCUS[0]:g},{FOCUS[1]:g}) eV/A^2 — elasticity effect & refit compensation')

# ---- quantitative mismatch summary: how much does production-flexible evaluation shift the interaction
#      if coefficients were fitted rigid (B), and how much does the stiffness-aware refit (C) change it ----
print("\n=== mismatch summary (kcal/mol, per stiffness) ===", flush=True)
print(f"{'k(kpar,kperp)':>16s} {'max|B-A|':>9s} {'mean|B-A|':>9s} {'max|C-A|':>9s} {'mean|C-A|':>9s}", flush=True)
for kpar, kperp in SCAN:
    dB = (results[(kpar, kperp)]['EsB'] - EsA) * ev2kcal
    dC = (results[(kpar, kperp)]['EsC'] - EsA) * ev2kcal
    print(f"({kpar:5g},{kperp:5g})   {np.abs(dB).max():9.3f} {np.abs(dB).mean():9.3f} {np.abs(dC).max():9.3f} {np.abs(dC).mean():9.3f}", flush=True)

print("DONE", flush=True)
