#!/usr/bin/python3 -u
"""Stiffness-aware fitting scan for flexible epairs (doc/plans/flexible_epairs_hessian_plan.md §0.0).

GOAL: not energy improvement, but CONSISTENCY between fitting and production MD.
Production MD runs flexible epairs on UFF-like springs (no SHAKE/RATTLE constraints).
So we compare three scenarios:
  A) rigid model, rigid fit x0                    — the stiffness-ignorant ideal
  B) flexible model with rigid-fit coefs x0       — the mistake: fit rigid, run flexible in MD
  C) flexible model with stiffness-aware fit x1   — correct: fit what you run
Key outputs: how much B deviates from A (the mismatch error of stiffness-ignorant fitting),
whether C recovers the reference curve in production mode, and how much x1 differs from x0.

Epairs are strictly neutral and interact only via short-range compact-support functions.
No charges on epairs, no epair-epair interactions (design constraints, §0.0).
"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from pyBall import FitREQ as fit
from fitreq_backend import FitReqSession, compute_fit_weights, ev2kcal
from linear_fit import linear_solve, rss_from_normal_eqs

HERE    = os.path.dirname(os.path.abspath(__file__))
XYZ     = os.path.join(HERE, 'wb97m_input', 'H2O-D1_H2O-A1.xyz')
DOF     = os.path.join(HERE, 'dofSelection_H2O_MorseSR.dat')
OUTDIR  = os.path.join(HERE, 'out_flex')
os.makedirs(OUTDIR, exist_ok=True)

np.set_printoptions(precision=5, suppress=True)

IBASIS, NPOW, RCUT = 2, 4, 4.0     # polyGauss, 4 powers
KMORSE, LEPAIRS    = 1.7, 1.5
KT_KCAL            = 5.0
NOUTER             = 3
DMAX, TOLF         = 0.3, 1e-7

# UFF-realistic stiffness (eV/A^2): bond stretch ~20-60, bending-derived transverse ~2-6
# plus one very soft case for qualitative contrast
SCAN = [(60.0, 6.0), (30.0, 3.0), (15.0, 1.5), (5.0, 0.5)]

def solve_apply():
    """Assemble normal equations at current geometry, solve, apply coefficients. Returns coefs per epair type."""
    ATWA, ATWb, sumWB2 = fit.buildNormalEqs_Epair()
    sol = linear_solve(ATWA, ATWb)
    x = sol['x']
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
        v = list(tr[te]); v[:4] = coefs[:4]
        tr[te] = v
        coefs_out[te] = coefs.copy()
    return coefs_out, rss_from_normal_eqs(x, ATWA, ATWb, sumWB2, x.size)

def set_coefs(coefs):
    tr = fit.typeREQs
    for te, c in coefs.items():
        v = list(tr[te]); v[:4] = c[:4]; tr[te] = v

def eval_errors():
    """Model energies at current geometry+coefs; returns (err, metrics, Emodel)."""
    _, Es, _ = fit.getEs(bOmp=False, bDOFtoTypes=False, bEs=True, bFs=False)
    n = min(len(Es), len(session.seq))
    Eref = session.get_shifted_energies()[:n]
    err  = Es[:n] - Eref
    w    = weights[:n]
    return err, {'sumWerr': float(np.sum(w*np.abs(err))), 'rmsd': float(np.sqrt(np.mean(err**2)))}, Es[:n]

print("="*70, flush=True)
print("Stiffness-aware fitting scan (production-consistency experiment)", flush=True)
print(f"  data: {os.path.basename(XYZ)}  basis=polyGauss npow={NPOW} rc={RCUT}", flush=True)
print("="*70, flush=True)

session = FitReqSession(XYZ, DOF)
fit.setEpairBasis(IBASIS, NPOW)
fit.setLinearEpairCutoff(RCUT)
fit.setGlobalParams(kMorse=KMORSE, Lepairs=LEPAIRS)

E_shifted = session.get_shifted_energies()
weights = compute_fit_weights(E_shifted, kT=KT_KCAL/ev2kcal)
weights = weights / weights.max()
fit.setWeights(weights)
print(f"nsamp={len(E_shifted)} weights: mean={weights.mean():.3f}", flush=True)

epair_types = sorted(t['ityp'] for t in session.get_present_types() if t['name'].startswith('E'))

# ---------- A) rigid fit ----------
print("\n--- A) rigid fit x0 ---", flush=True)
fit.clearEpairRelax()
for te in epair_types: fit.setEpairStiffness(te, 0.0, 0.0)
x0, rss0 = solve_apply()
err_A, mA, E_A = eval_errors()
print(f"  rigid: Sumw|err|={mA['sumWerr']:.4f} eV  RMSD={mA['rmsd']*ev2kcal:.4f} kcal/mol", flush=True)
for te, c in x0.items(): print(f"    x0 {fit.getAtomTypeName(te)} coefs={c}", flush=True)

results = {'A': {'E': E_A, 'err': err_A}}
rows = []

for kpar, kperp in SCAN:
    label = f"k=({kpar:g},{kperp:g})"
    print(f"\n--- {label} eV/A^2 ---", flush=True)
    for te in epair_types: fit.setEpairStiffness(te, kpar, kperp)

    # B) ignorant production: rigid coefs x0, but epairs relaxed as in MD
    set_coefs(x0)
    fit.clearEpairRelax()
    statsB, nfailB = fit.relaxEpairs(niter=20, dmax=DMAX, tolF=TOLF)
    err_B, mB, E_B = eval_errors()
    dE_mismatch = E_B - E_A     # pure stiffness-mismatch shift at fixed coefs
    print(f"  B) ignorant production (x0, relaxed): Sumw|err|={mB['sumWerr']:.4f}  max|d|={statsB[:,3].max():.4f}  mismatch |dE| max={np.abs(dE_mismatch).max()*ev2kcal:.3f} mean={np.abs(dE_mismatch).mean()*ev2kcal:.4f} kcal/mol", flush=True)

    # C) stiffness-aware fit: iterate relax+refit starting from x0
    set_coefs(x0)
    fit.clearEpairRelax()
    for iout in range(NOUTER):
        stats, nfail = fit.relaxEpairs(niter=20, dmax=DMAX, tolF=TOLF)
        x1, rss = solve_apply()
        err_C, mC, E_C = eval_errors()
        print(f"  C) outer {iout}: Sumw|err|={mC['sumWerr']:.4f} maxres={stats[:,1].max():.1e} max|d|={stats[:,3].max():.4f} nfail={nfail}", flush=True)
    # coefficient drift x1 vs x0
    drift = {te: float(np.abs(x1[te]-x0[te]).max()) for te in x0}
    print(f"  coef drift max|x1-x0|: " + " ".join(f"{fit.getAtomTypeName(te)}={drift[te]:.3f}" for te in drift), flush=True)
    # final consistency check: does C match the reference better in production mode than B?
    impr_BtoC = mB['sumWerr'] - mC['sumWerr']
    print(f"  production-mode error: B={mB['sumWerr']:.4f} -> C={mC['sumWerr']:.4f} eV (improvement {impr_BtoC:+.4f});  rigid baseline A={mA['sumWerr']:.4f}", flush=True)
    results[label] = {'E_B': E_B, 'E_C': E_C, 'err_B': err_B, 'err_C': err_C, 'mismatch': dE_mismatch, 'stats': stats.copy()}
    rows.append((label, stats[:,3].max(), np.abs(dE_mismatch).max()*ev2kcal, mB['sumWerr'], mC['sumWerr'], impr_BtoC))

for te in epair_types: fit.setEpairStiffness(te, 0.0, 0.0)
fit.clearEpairRelax()

print("\n" + "="*70, flush=True)
print("SUMMARY — stiffness-mismatch and production-consistency", flush=True)
print(f"  A) rigid fit/eval baseline: Sumw|err|={mA['sumWerr']:.4f} eV", flush=True)
print(f"  {'stiffness':16s} {'max|d|A':>8s} {'mismatch':>9s} {'B err':>8s} {'C err':>8s} {'B->C gain':>10s}", flush=True)
print(f"  {'':16s} {'':8s} {'kcal/mol':>9s} {'eV':>8s} {'eV':>8s} {'eV':>10s}", flush=True)
for label, md, mm, b, c, g in rows:
    print(f"  {label:16s} {md:8.4f} {mm:9.3f} {b:8.4f} {c:8.4f} {g:+10.4f}", flush=True)

# ---------- plots ----------
print("\n--- plotting ---", flush=True)
# NOTE: the scan is 2D (37 angles x 37 distances) — use scatter + per-distance means over angles,
# line plots through sample order produce zigzag artifacts by jumping across angle rows.
Eref_s = session.get_shifted_energies()[:len(err_A)]
seq = session.seq
x_ax = session.distances[seq[:len(err_A), 1]]
ang_s = session.angles[seq[:len(err_A), 0]]
order = np.argsort(x_ax)
colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(SCAN)))

def binned_mean(x, y):
    """mean of y within each unique distance x (grid is regular)."""
    out = np.full_like(y, np.nan)
    for xv in np.unique(x):
        m = x == xv
        out[m] = np.mean(y[m])
    return out

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

ax = axes[0, 0]
sc = ax.scatter(x_ax, Eref_s*ev2kcal, c=ang_s, cmap='coolwarm', s=2, label='DFT reference')
ax.scatter(x_ax, E_A*ev2kcal, c='k', s=1, alpha=0.4, label='A rigid(x0)')
ax.set_xlim(1.5, 5); ax.set_ylim(-10, 30)
plt.colorbar(sc, ax=ax, label='angle [deg]')
ax.set_xlabel('distance [A]'); ax.set_ylabel('E [kcal/mol]'); ax.legend(fontsize=7)
ax.set_title('interaction energies: DFT (colored by angle) vs rigid fit (black)')
ax.grid(alpha=0.3)

ax = axes[0, 1]
ax.axhline(0, color='k', lw=0.5)
for (kpar, kperp), c in zip(SCAN, colors):
    label = f"k=({kpar:g},{kperp:g})"
    mm = results[label]['mismatch']*ev2kcal
    ax.scatter(x_ax, mm, color=c, s=1, alpha=0.25)
    ax.plot(np.unique(x_ax), [np.mean(mm[x_ax==xv]) for xv in np.unique(x_ax)], color=c, lw=2, label=f"{label} mean")
ax.set_xlim(1.5, 6)
ax.set_xlabel('distance [A]'); ax.set_ylabel('E_flex(x0) - E_rigid(x0) [kcal/mol]'); ax.legend(fontsize=7)
ax.set_title('stiffness-mismatch: error made if fitted rigid but run flexible in MD')
ax.grid(alpha=0.3)

ax = axes[1, 0]
ax.axhline(0, color='k', lw=0.5)
for (kpar, kperp), c in zip(SCAN, colors):
    label = f"k=({kpar:g},{kperp:g})"
    eb = results[label]['err_B']*ev2kcal; ec = results[label]['err_C']*ev2kcal
    xu = np.unique(x_ax)
    ax.plot(xu, [np.mean(np.abs(eb[x_ax==xv])) for xv in xu], ':', color=c, lw=1.5)
    ax.plot(xu, [np.mean(np.abs(ec[x_ax==xv])) for xv in xu], '-', color=c, lw=2, label=label)
ea = err_A*ev2kcal
ax.plot(np.unique(x_ax), [np.mean(np.abs(ea[x_ax==xv])) for xv in np.unique(x_ax)], 'k--', lw=1, label='A rigid')
ax.set_xlim(1.5, 5)
ax.set_xlabel('distance [A]'); ax.set_ylabel('mean |model - ref| over angles [kcal/mol]'); ax.legend(fontsize=7)
ax.set_title('production-mode mean abs residual: B ignorant (dotted) vs C aware (solid)')
ax.grid(alpha=0.3)

ax = axes[1, 1]
for (kpar, kperp), c in zip(SCAN, colors):
    label = f"k=({kpar:g},{kperp:g})"
    dm = results[label]['stats'][:, 3][:len(x_ax)]
    ax.scatter(x_ax, dm, color=c, s=1, alpha=0.25)
    ax.plot(np.unique(x_ax), [np.mean(dm[x_ax==xv]) for xv in np.unique(x_ax)], color=c, lw=2, label=label)
ax.set_xlim(1.5, 6)
ax.set_xlabel('distance [A]'); ax.set_ylabel('max |delta| per sample [A]'); ax.legend(fontsize=7)
ax.set_title('epair displacement magnitude (points: samples, lines: mean over angles)')
ax.grid(alpha=0.3)

plt.tight_layout()
f1 = os.path.join(OUTDIR, 'stiffness_consistency_H2O.png')
plt.savefig(f1, dpi=150)
print(f"  saved {f1}", flush=True)
print("\nDONE", flush=True)
