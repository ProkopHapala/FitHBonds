#!/usr/bin/python3 -u
"""Verify that Emodel = Ebase + phi^T x when epair params are zeroed.
This checks the fundamental consistency between the fit objective and the model evaluation."""
import sys, os, numpy as np
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from pyBall import FitREQ as fit
from fitreq_backend import FitReqSession, ev2kcal

DATA_DIR = "/home/prokop/Desktop/CARBSIS/PEOPLE/Paolo/HbondFit_small_mols_2025_08_15/confs/wb97m-split/"
DOF_FILE = "dofSelection_H2O_MorseSR.dat"

def main():
    xyz_files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.xyz')])
    xyz_path = os.path.join(DATA_DIR, xyz_files[0])
    dof_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), DOF_FILE)
    print(f"Loading: xyz={xyz_path} dof={dof_path}")

    session = FitReqSession(xyz_path, dof_path)
    fit.setEpairBasis(2, 2)  # polyGauss, npow=2
    fit.setLinearEpairCutoff(4.0)
    fit.setGlobalParams(kMorse=1.7, Lepairs=1.5)

    # Verify epair params are zeroed
    print("\n--- Present types ---")
    for tinfo in session.get_present_types():
        print(f"  type {tinfo['ityp']:3d} {tinfo['name']:8s} REQH={tinfo['REQH']}")

    # Get mapping
    mapping = fit.getPairFitsMapping()
    npar = max(col for _, _, col in mapping) + 2  # max col + npow
    print(f"\nMapping: npar={npar}")
    for te, ta, col in mapping:
        te_name = fit.getAtomTypeName(te)
        ta_name = fit.getAtomTypeName(ta)
        print(f"  te={te:3d}({te_name:8s}) ta={ta:3d}({ta_name:8s}) col={col}")

    # Set test coefficients
    test_coefs = np.array([0.05, -0.10])  # [c0, c1] for each epair type

    # Apply to epair types
    type_params = {}
    for tinfo in session.get_present_types():
        ityp = tinfo['ityp']
        type_params[ityp] = list(tinfo['REQH'])

    epair_types = {t['ityp'] for t in session.get_present_types() if t['name'].startswith('E')}
    for te in epair_types:
        type_params[te] = [test_coefs[0], test_coefs[1], 0.0, 0.0]
        name = fit.getAtomTypeName(te)
        print(f"\n  Set {name} (type {te}): coefs={test_coefs}")

    # Evaluate full model with these coefficients
    Gm = session.evaluate(type_params, kMorse=1.7, Lepairs=1.5)
    seq = session.seq
    Emodel = Gm[seq[:, 0], seq[:, 1]]

    # Compute Ebase (evalSampleBaseAtoms) for each sample
    nsamp = len(Emodel)
    Ebase = np.array([fit.evalSampleBaseAtoms(i) for i in range(nsamp)])

    # Compute phi^T x for each sample
    phi_x = np.zeros(nsamp)
    for i in range(nsamp):
        phi = fit.evalSampleCorrectionPhi_Epair(i, npar)
        # Build x vector: for each epair type, set the coefficients
        x = np.zeros(npar)
        for te, ta, col in mapping:
            te_name = fit.getAtomTypeName(te)
            if te_name.startswith('E'):
                x[col] = test_coefs[0]
                x[col+1] = test_coefs[1]
        phi_x[i] = np.dot(phi, x)

    # Also get Eref
    Eref = session.Gref[seq[:, 0], seq[:, 1]]

    # Check: Emodel should equal Ebase + phi^T x
    E_model_pred = Ebase + phi_x
    diff = Emodel - E_model_pred

    print(f"\n--- Consistency check (eV) ---")
    print(f"  Emodel[0:5]      = {Emodel[:5]}")
    print(f"  Ebase[0:5]       = {Ebase[:5]}")
    print(f"  phi^T x[0:5]     = {phi_x[:5]}")
    print(f"  Ebase+phi^T x[0:5]={E_model_pred[:5]}")
    print(f"  diff[0:5]        = {diff[:5]}")
    print(f"  max|diff|        = {np.max(np.abs(diff)):.6e}")
    print(f"  mean|diff|       = {np.mean(np.abs(diff)):.6e}")
    print(f"  RMS|diff|        = {np.sqrt(np.mean(diff**2)):.6e}")

    # Also check with zero coefficients
    print("\n--- Zero coefficient check ---")
    for te in epair_types:
        type_params[te] = [0.0, 0.0, 0.0, 0.0]
    Gm0 = session.evaluate(type_params, kMorse=1.7, Lepairs=1.5)
    Emodel0 = Gm0[seq[:, 0], seq[:, 1]]
    diff0 = Emodel0 - Ebase
    print(f"  Emodel(0)[0:5]   = {Emodel0[:5]}")
    print(f"  Ebase[0:5]       = {Ebase[:5]}")
    print(f"  diff0[0:5]       = {diff0[:5]}")
    print(f"  max|diff0|       = {np.max(np.abs(diff0)):.6e}")
    print(f"  mean|diff0|      = {np.mean(np.abs(diff0)):.6e}")

    # Check if the difference is from epair-epair or epair-real Coulomb
    print("\n--- Per-sample analysis (first 10) ---")
    for i in range(min(10, nsamp)):
        print(f"  samp {i:3d}: Emodel={Emodel[i]:12.6e} Ebase={Ebase[i]:12.6e} phi_x={phi_x[i]:12.6e} "
              f"pred={E_model_pred[i]:12.6e} diff={diff[i]:12.6e} Eref={Eref[i]:12.6e}")

if __name__ == '__main__':
    main()
