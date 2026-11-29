#!/usr/bin/python3 -u
"""Verification for flexible epair relaxation (doc/plans/flexible_epairs_hessian_plan.md).

Tests:
1. Force parity: evalEpairForcesHessian vs finite difference of evalSampleEnergy (stiffness=0 => no elastic contamination)
2. Hessian parity: analytic H vs finite difference of the force
3. Consistency identity with nonzero displacement: Emodel = Ebase + phi^T x
4. Newton solver: convergence, variational property (E* <= E_rigid), stiff-spring perturbative limit
5. OpenMP/serial parity is inherent (same code path); rigid regression is test_linear_epair_headless.py
"""
import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))  # insert(0): PYTHONPATH contains FireCore which also has pyBall
from pyBall import FitREQ as fit
from fitreq_backend import FitReqSession

HERE = os.path.dirname(os.path.abspath(__file__))
XYZ  = os.path.join(HERE, 'wb97m_input', 'H2O-D1_H2O-A1.xyz')
DOF  = os.path.join(HERE, 'dofSelection_H2O_MorseSR.dat')

np.set_printoptions(precision=6, suppress=True)
nfail = 0

def check(name, cond, detail=""):
    global nfail
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)
    if not cond: nfail += 1

print("="*70)
print("Flexible epair relaxation verification")
print("="*70, flush=True)

# ---------- setup ----------
session = FitReqSession(XYZ, DOF)
fit.setEpairBasis(2, 2)          # polyGauss, npow=2
fit.setLinearEpairCutoff(4.0)
fit.setGlobalParams(kMorse=1.7, Lepairs=1.5)

# nonzero SR coefficients so forces are nonzero
test_coefs = np.array([0.05, -0.10])
type_params = {t['ityp']: list(t['REQH']) for t in session.get_present_types()}
epair_types = sorted(t['ityp'] for t in session.get_present_types() if t['name'].startswith('E'))
print(f"epair types: {[(t, fit.getAtomTypeName(t)) for t in epair_types]}", flush=True)
for te in epair_types:
    type_params[te] = [test_coefs[0], test_coefs[1], 0.0, 0.0]

# apply coefficients by direct typeREQs write (same as session.evaluate does internally)
tr = fit.typeREQs
for ityp, v in type_params.items():
    tr[ityp] = v

nsamp = len(session.seq)
print(f"nsamp={nsamp}", flush=True)

# pick a sample with strong interaction (middle of scan)
isamp = nsamp // 2
nep = fit.getNEpairsSample(isamp)
layout = fit.getSampleLayout(isamp, natoms=64)
print(f"test sample {isamp}: nep={nep} natoms={layout['natoms']} n0={layout['n0']}", flush=True)

# ======================================================================
print("\n--- 1. Force parity (analytic vs FD of evalSampleEnergy) ---", flush=True)
# stiffness zero => elastic energy zero => energy depends on dpos only via interaction
h = 1e-5
max_err_F = 0.0
for iEpair in range(nep):
    dpos0 = np.zeros((nep, 3))
    fit.setEpairDpos(isamp, dpos0)
    Fep, Hep = fit.evalEpairForcesHessian(isamp)
    for dim in range(3):
        dp = dpos0.copy(); dp[iEpair, dim] = +h; fit.setEpairDpos(isamp, dp)
        Ep = fit.evalSampleEnergy(isamp)
        dp = dpos0.copy(); dp[iEpair, dim] = -h; fit.setEpairDpos(isamp, dp)
        Em = fit.evalSampleEnergy(isamp)
        # energy derivative: dE/d(delta) ; force = -dE/ddelta
        f_fd = -(Ep - Em) / (2*h)
        err = abs(f_fd - Fep[iEpair, dim])
        rel = err / max(abs(Fep[iEpair, dim]), 1e-8)
        max_err_F = max(max_err_F, rel)
fit.setEpairDpos(isamp, np.zeros((nep, 3)))
print(f"  max relative force error: {max_err_F:.3e}", flush=True)
check("force parity", max_err_F < 1e-4, f"max rel err {max_err_F:.2e}")

# ======================================================================
print("\n--- 2. Hessian parity (analytic vs FD of force) ---", flush=True)
fit.setEpairDpos(isamp, np.zeros((nep, 3)))
max_err_H = 0.0
hH = 1e-4
for iEpair in range(nep):
    dpos0 = np.zeros((nep, 3))
    fit.setEpairDpos(isamp, dpos0)
    Fep0, Hep0 = fit.evalEpairForcesHessian(isamp)
    for dim in range(3):
        dp = dpos0.copy(); dp[iEpair, dim] = +hH; fit.setEpairDpos(isamp, dp)
        Fp, _ = fit.evalEpairForcesHessian(isamp)
        dp = dpos0.copy(); dp[iEpair, dim] = -hH; fit.setEpairDpos(isamp, dp)
        Fm, _ = fit.evalEpairForcesHessian(isamp)
        # H = d(grad)/dp = -dF/dp  (Hessian of ENERGY; F is force=-grad)
        Hfd = -(Fp[iEpair] - Fm[iEpair]) / (2*hH)
        err = np.abs(Hfd - Hep0[iEpair][dim]).max()   # Hep0[i][dim,:] is row dim = d²E/dp_dim dp_vec
        scale = max(np.abs(Hep0[iEpair]).max(), 1e-8)
        max_err_H = max(max_err_H, err/scale)
fit.setEpairDpos(isamp, np.zeros((nep, 3)))
print(f"  max relative Hessian error: {max_err_H:.3e}", flush=True)
check("Hessian parity", max_err_H < 1e-3, f"max rel err {max_err_H:.2e}")

# ======================================================================
print("\n--- 3. Consistency identity with nonzero displacement: Emodel = Ebase + phi^T x ---", flush=True)
# small random displacements (deterministic seed)
rng = np.random.default_rng(42)
for i in range(nsamp):
    nepi = fit.getNEpairsSample(i)
    if nepi > 0:
        fit.setEpairDpos(i, rng.normal(scale=0.05, size=(nepi, 3)))
# NOTE: stiffness still zero here => elastic energy zero; identity is about interaction part.
# Set nonzero stiffness so elastic energy is included and must cancel consistently.
for te in epair_types:
    fit.setEpairStiffness(te, 20.0, 5.0)

mapping = fit.getPairFitsMapping()
npar = max(col for _, _, col in mapping) + 2
Emodel = np.array([fit.evalSampleEnergy(i) for i in range(nsamp)])
Ebase  = np.array([fit.evalSampleBaseAtoms(i) for i in range(nsamp)])
phi_x  = np.zeros(nsamp)
x = np.zeros(npar)
for te, ta, col in mapping:
    if fit.getAtomTypeName(te).startswith('E'):
        x[col] = test_coefs[0]; x[col+1] = test_coefs[1]
for i in range(nsamp):
    phi = fit.evalSampleCorrectionPhi_Epair(i, npar)
    phi_x[i] = phi @ x
diff = Emodel - (Ebase + phi_x)
print(f"  max|diff| = {np.abs(diff).max():.3e}  mean|diff| = {np.abs(diff).mean():.3e}", flush=True)
check("consistency identity with delta!=0", np.abs(diff).max() < 1e-8, f"max {np.abs(diff).max():.2e}")

# reset displacements
fit.clearEpairRelax()

# ======================================================================
print("\n--- 4. Newton solver ---", flush=True)
stats, nfail_relax = fit.relaxEpairs(niter=10, dmax=0.3, tolF=1e-8)
res_max = stats[:, 1].max()
mincurv = stats[:, 2].min()
maxd    = stats[:, 3].max()
print(f"  nfail={nfail_relax} maxresidual={res_max:.3e} mincurv={mincurv:.3e} max|delta|={maxd:.4f}", flush=True)
check("relaxation converged (residual < 1e-6)", res_max < 1e-6, f"max res {res_max:.2e}")
check("no negative curvature", mincurv > 0.0, f"min curv {mincurv:.2e}")

# variational: relaxed energy <= rigid energy per sample
Eflex = np.array([fit.evalSampleEnergy(i) for i in range(nsamp)])
fit.clearEpairRelax()
Erigid = np.array([fit.evalSampleEnergy(i) for i in range(nsamp)])
dE = Eflex - Erigid
print(f"  energy change: max={dE.max():.3e} (must be <= tol)  min={dE.min():.3e}  mean={dE.mean():.3e}", flush=True)
check("variational E* <= E_rigid", dE.max() < 1e-10, f"max dE {dE.max():.2e}")

# stiff-spring perturbative limit: re-relax and compare to -1/2 F^T K^-1 F
fit.clearEpairRelax()
dElin = np.zeros(nsamp)
for i in range(nsamp):
    nepi = fit.getNEpairsSample(i)
    if nepi == 0: continue
    Fep, _ = fit.evalEpairForcesHessian(i)
    lay = fit.getSampleLayout(i, natoms=64)
    dirs = lay['dirs']
    atypes = lay['atype']
    bs = lay['bs'].astype(int)
    for e in range(nepi):
        iE = bs[e, 1]
        te = atypes[iE]
        # stiffness kpar=20, kperp=5 (set above for all epair types)
        kp, kt = 20.0, 5.0
        d = dirs[e]
        F = Fep[e]
        Fpar = F @ d
        Fperp2 = F @ F - Fpar**2
        dElin[i] += -0.5*(Fpar**2/kp + Fperp2/kt)
stats2, _ = fit.relaxEpairs(niter=10, dmax=0.3, tolF=1e-8)
Eflex2 = np.array([fit.evalSampleEnergy(i) for i in range(nsamp)])
dEnum = Eflex2 - Erigid
# compare only samples with significant response
mask = np.abs(dElin) > 1e-6
if mask.sum() > 0:
    ratio = dEnum[mask] / dElin[mask]
    print(f"  explicit/linear-response ratio: mean={ratio.mean():.3f} min={ratio.min():.3f} max={ratio.max():.3f} (n={mask.sum()})", flush=True)
    check("perturbative limit (ratio within 0.5-2.0)", np.all((ratio > 0.5) & (ratio < 2.0)), f"range [{ratio.min():.2f},{ratio.max():.2f}]")
else:
    print("  WARNING: no samples with significant linear response — perturbative test vacuous", flush=True)
    check("perturbative test non-vacuous", False, "no significant response")

print("\n" + "="*70)
print(f"TOTAL: {'ALL PASS' if nfail == 0 else f'{nfail} FAILURES'}", flush=True)
print("="*70, flush=True)
sys.exit(0 if nfail == 0 else 1)
