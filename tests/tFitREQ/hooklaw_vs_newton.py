#!/usr/bin/python3 -u
"""Hook-law vs converged Newton relaxation comparison — fixed rigid-fitted coefficients.

Implements doc/plans/flexible_epairs_hessian_plan.md §11 exactly:
Three curves per stiffness, SAME coefficients (one rigid fit), SAME anchor geometry:
  E0  rigid            — displacements zero
  EH  Hook-law         — δ_H = K⁻¹F(0) decomposed along/perpendicular to anchor direction
  EN  Newton converged — δ* from relaxEpairs
All evaluated as FULL energies at actual displaced positions including spring cost (elastic
energy is inside the evaluators). NO stiffness-aware refitting in this comparison.

Reports: weighted mean/max gaps EH-EN, shifts vs rigid, attractive-subset (Eref<=-2 kcal/mol)
maxima, displacement differences, Hook residual forces, Newton failures, count of EH>E0
(Hook-law energy above rigid baseline — preserved per plan, not masked).
"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from pyBall import FitREQ as fit
from fitreq_backend import (FitReqSession, compute_fit_weights, ev2kcal, shift_grid,
                            parse_scan_planes, scan_plane_seqs, to_grid, solve_epair_coefs, set_epair_coefs, eval_all_Es,
                            plot_profile_comparison, plot_profile_shifts)

HERE    = os.path.dirname(os.path.abspath(__file__))
XYZ     = os.path.join(HERE, 'wb97m_input', 'H2O-D1_H2O-A1.xyz')
DOF     = os.path.join(HERE, 'dofSelection_H2O_MorseSR.dat')
OUTDIR  = os.path.join(HERE, 'out_flex')
os.makedirs(OUTDIR, exist_ok=True)

IBASIS, NPOW, RCUT = 2, 4, 4.0
KMORSE, LEPAIRS    = 1.7, 1.5
KT_KCAL            = 5.0
STIFFNESSES        = [(10.0, 10.0), (1.0, 1.0), (1.0, 0.5)]   # production-like + soft breakdown cases
EATTRACT_KCAL      = -2.0    # attractive subset threshold (as audit §7.2)

print("=== Hook-law vs Newton relaxation comparison ===", flush=True)
planes  = parse_scan_planes(XYZ)
seqs    = scan_plane_seqs(XYZ)
session = FitReqSession(XYZ, DOF)
fit.setEpairBasis(IBASIS, NPOW)
fit.setLinearEpairCutoff(RCUT)
fit.setGlobalParams(kMorse=KMORSE, Lepairs=LEPAIRS)
E_shifted = session.get_shifted_energies()
weights = compute_fit_weights(E_shifted, kT=KT_KCAL/ev2kcal); weights /= weights.max()
fit.setWeights(weights)
epair_types = sorted(t['ityp'] for t in session.get_present_types() if t['name'].startswith('E'))
Erefs  = session.Erefs_raw
nsamp  = len(Erefs)
print(f"  {nsamp} samples, epair types {epair_types}", flush=True)

print("rigid fit (coefficients fixed for whole experiment) ...", flush=True)
fit.clearEpairRelax()
for te in epair_types: fit.setEpairStiffness(te, 0.0, 0.0)
x0 = solve_epair_coefs(fit, NPOW)
E0 = eval_all_Es(fit)          # rigid reference curve — δ=0 => stiffness-independent

iattr = Erefs <= EATTRACT_KCAL/ev2kcal
print(f"  attractive subset: {iattr.sum()} frames with Eref <= {EATTRACT_KCAL} kcal/mol", flush=True)

def hooklaw_displace(kpar, kperp):
    """Measure F0 at zero displacement per sample and install δ_H = K⁻¹F0 decomposed per anchor direction.
    Returns per-sample dicts with δ_H and F0 for later residual checks."""
    fit.clearEpairRelax()
    per_sample = []
    for isamp in range(nsamp):
        nep    = fit.getNEpairsSample(isamp)
        layout = fit.getSampleLayout(isamp, natoms=64)
        dirs   = layout['dirs']                  # [nep,3] anchor directions in epair order
        Fep, _ = fit.evalEpairForcesHessian(isamp)   # interaction force at ZERO displacement
        dH = np.zeros((nep, 3))
        for e in range(nep):
            a  = dirs[e]; F = Fep[e]
            Fa = float(np.dot(a, F))
            dH[e] = a*(Fa/kpar) + (F - a*Fa)/kperp
        fit.setEpairDpos(isamp, dH)
        per_sample.append({'dH': dH, 'F0': Fep.copy()})
    return per_sample

def residual_at_hook(per_sample):
    """Re-evaluate interaction force at installed δ_H. Since K·δ_H = F0 exactly by construction,
    the total residual force is F(δ_H) - F0. Returns max/mean magnitude over all epairs."""
    rmax_all = 0.0; rsum = 0.0; n = 0
    for isamp in range(nsamp):
        Fep, _ = fit.evalEpairForcesHessian(isamp)   # positions now include δ_H
        R = Fep - per_sample[isamp]['F0']
        rn = np.linalg.norm(R, axis=1)
        rmax_all = max(rmax_all, float(rn.max())); rsum += float(rn.sum()); n += len(rn)
    return rmax_all, rsum/n

results = {}
for kpar, kperp in STIFFNESSES:
    print(f"stiffness ({kpar:g},{kperp:g}) ...", flush=True)
    for te in epair_types: fit.setEpairStiffness(te, kpar, kperp)

    ps  = hooklaw_displace(kpar, kperp)
    EH  = eval_all_Es(fit)
    rF_max, rF_mean = residual_at_hook(ps)

    fit.clearEpairRelax()
    stats, nfail = fit.relaxEpairs(niter=20, dmax=0.3, tolF=1e-7)
    EN = eval_all_Es(fit)

    # displacement comparison + leading-order diagnostic
    ddmax = 0.0; dHmax = 0.0; dNmax = 0.0; dElead = np.zeros(nsamp)
    for isamp in range(nsamp):
        dS = fit.getEpairDpos(isamp)
        dH = ps[isamp]['dH']
        ddmax = max(ddmax, float(np.abs(dS - dH).max()))
        dHmax = max(dHmax, float(np.abs(dH).max())); dNmax = max(dNmax, float(np.abs(dS).max()))
        F0 = ps[isamp]['F0']
        # leading-order energy shift estimate -1/2 Σ F0·K⁻¹F0 — recompute decomposition magnitudes
        acc = 0.0
        layout = fit.getSampleLayout(isamp, natoms=64)
        for e in range(len(F0)):
            a = layout['dirs'][e]; F = F0[e]
            Fa = float(np.dot(a, F)); Fp = F - a*Fa
            acc += Fa*Fa/kpar + float(np.dot(Fp, Fp))/kperp
        dElead[isamp] = -0.5*acc

    results[(kpar, kperp)] = {'EH': EH, 'EN': EN, 'rF_max': rF_max, 'rF_mean': rF_mean,
                              'nfail': nfail, 'ddmax': ddmax, 'dHmax': dHmax, 'dNmax': dNmax, 'dElead': dElead}
    print(f"  done: nfail={nfail} max|dH|={dHmax:.4f} max|d*|={dNmax:.4f} max|d*-dH|={ddmax:.4f} A", flush=True)

for te in epair_types: fit.setEpairStiffness(te, 0.0, 0.0)
fit.clearEpairRelax()

# ---------- numeric report ----------
print("\n=== Hook-law vs Newton report (energies in kcal/mol, shifts negative = lowering) ===", flush=True)
print(f"{'k':>10s} {'wmean(EH-EN)':>12s} {'max|EH-EN|':>10s} {'wmean(EN-E0)':>12s} {'max|EN-E0|':>10s} {'attr max|EN-E0|':>15s} {'wmean(EH-E0)':>12s} {'#EH>E0':>7s} {'resF max':>9s}", flush=True)
wsum = weights.sum()
for kpar, kperp in STIFFNESSES:
    r = results[(kpar, kperp)]
    gHN = (r['EH'] - r['EN']) * ev2kcal
    sN  = (r['EN'] - E0)      * ev2kcal
    sH  = (r['EH'] - E0)      * ev2kcal
    wmHN = float((weights*np.abs(gHN)).sum()/wsum); mxHN = float(np.abs(gHN).max())
    wmN  = float((weights*sN).sum()/wsum);          mxN  = float(np.abs(sN).max())
    wmH  = float((weights*sH).sum()/wsum)
    attN = float(np.abs(sN[iattr]).max()) if iattr.any() else 0.0
    nabove = int((r['EH'] > E0 + 1e-12).sum())
    print(f"({kpar:4g},{kperp:4g}) {wmHN:12.4f} {mxHN:10.4f} {wmN:12.4f} {mxN:10.4f} {attN:15.4f} {wmH:12.4f} {nabove:7d} {r['rF_max']:9.3f}", flush=True)
    # leading-order diagnostic vs actual Newton shift
    sN_ev = r['EN'] - E0
    rat = np.where(np.abs(r['dElead']) > 1e-12, sN_ev/np.where(r['dElead']==0, 1, r['dElead']), np.nan)
    print(f"    leading-estimate ratio (EN-E0)/ΔE_lead: median {np.nanmedian(rat):.3f}  [1.0 = harmonic/spring-dominated]", flush=True)

# ---------- plots per plane: canonical profile comparison + shift profiles ----------
for pname, seq in seqs.items():
    idx = np.array([s[0] for s in seq], dtype=int)
    plane = planes[pname]
    a, d = plane['angles'], plane['distances']
    Gref_raw = to_grid(Erefs, plane)
    GRS, ref_shift = shift_grid(Gref_raw)
    GRS_k = GRS * ev2kcal
    G0_k  = (to_grid(E0, plane) - ref_shift) * ev2kcal
    for kpar, kperp in STIFFNESSES:
        r = results[(kpar, kperp)]
        GH_k = (to_grid(r['EH'], plane) - ref_shift) * ev2kcal
        GN_k = (to_grid(r['EN'], plane) - ref_shift) * ev2kcal
        ktag = f"k{kpar:g}_{kperp:g}"
        # 1) full energy profiles overlaid — canonical plot_profile_comparison
        plot_profile_comparison(a, d, GRS_k, [(G0_k, 'rigid', '#888888'), (GH_k, 'Hook-law', '#FF9800'), (GN_k, 'Newton conv', '#F44336')],
                                os.path.join(OUTDIR, f'hooknewton_{ktag}_{pname}scan.png'),
                                suptitle=f'{pname}-scan Hook vs Newton stiffness ({kpar:g},{kperp:g}) eV/A^2')
        # 2) shift profiles so small gaps stay visible: EN-E0, EH-E0, EH-EN
        plot_profile_shifts(a, d, GRS_k, [(GN_k-G0_k, 'E_Newton - E_rigid', '#F44336', '-'),
                                          (GH_k-G0_k, 'E_Hook - E_rigid',   '#FF9800', '--'),
                                          (GH_k-GN_k, 'E_Hook - E_Newton',  '#333333', ':')],
                            os.path.join(OUTDIR, f'hooknewton_shifts_{ktag}_{pname}scan.png'),
                            suptitle=f'{pname}-scan relaxation shifts stiffness ({kpar:g},{kperp:g}) eV/A^2')

print("DONE", flush=True)
