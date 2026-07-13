#!/usr/bin/env python3
"""Diagnostic: compare y vs z direction linear fit for H2O+H2O system.
Mimics the GUI's exact weight computation and fit flow."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from pyBall import FitREQ as fit
from fitreq_backend import FitReqSession, compute_fit_weights, ev2kcal

data_dir = '/home/prokop/Desktop/CARBSIS/PEOPLE/Paolo/HbondFit_small_mols_2025_08_15/confs/wb97m-split/'
dof_path = os.path.join(os.path.dirname(__file__), 'dofSelection_H2O_MorseSR.dat')

# Redirect C++ stdout to /dev/null
devnull_fd = os.open('/dev/null', os.O_WRONLY)
saved_fd = os.dup(1)

def suppress_cpp():
    os.dup2(devnull_fd, 1)

def restore_cpp():
    os.dup2(saved_fd, 1)

# GUI defaults
kT_kcal = 1.0
clamp_start_kcal = 3.0
clamp_max_kcal = 5.0
kcal2eV = 1.0 / ev2kcal
kT = kT_kcal * kcal2eV
E_clamp_start = clamp_start_kcal * kcal2eV
E_clamp_max = clamp_max_kcal * kcal2eV

results = {}
for direction in ['z']:
    xyz = f'H2O-A1_H2O-D1-{direction}.xyz'
    xyz_path = os.path.join(data_dir, xyz)
    if not os.path.exists(xyz_path):
        print(f'{direction}: file not found: {xyz_path}')
        continue

    suppress_cpp()
    try:
        session = FitReqSession(xyz_path, dof_path)
        fit.setEpairBasis(2, 2)  # polyGauss, npow=2
        fit.setEpairPowScheme(0)  # sequential
        fit.setLinearEpairCutoff(4.0)
        fit.setGlobalParams(kMorse=1.7, Lepairs=1.5)
        # Match GUI filter settings (115 kcal/mol cut, 46 start)
        fit.setFilter(EmodelCut=115.0*kcal2eV, EmodelCutStart=46.0*kcal2eV,
                      ListOverRepulsive=-1, PrintOverRepulsive=-1, DiscardOverRepulsive=-1)
        nbatch = fit.nbatch

        # GUI uses get_shifted_energies for weights
        E_shifted = session.get_shifted_energies()
        weights = compute_fit_weights(E_shifted, kT=kT, E_clamp_start=E_clamp_start, E_clamp_max=E_clamp_max)
        fit.setWeights(weights)

        # Eref from session (shifted ref energies)
        Eref = E_shifted
        Ebase = np.array([fit.evalSampleBaseAtoms(i) for i in range(nbatch)])

        # === Reproduce GUI flow: evaluate model before fit ===
        # GUI calls session.evaluate() with current type params before fit button
        type_params = {}
        for t in session.get_present_types():
            type_params[t['ityp']] = t['REQH']
        session.evaluate(type_params, kMorse=1.7, Lepairs=1.5)
        # Now try building normal equations AFTER evaluate
        ATWA2, ATWb2, sumWB2_2 = fit.buildNormalEqs_Epair()

        # Also try without the evaluate step
        ATWA, ATWb, sumWB2 = fit.buildNormalEqs_Epair()
        npar = ATWA.shape[0]

        phis = []
        for i in range(min(10, nbatch)):
            phi = fit.evalSampleCorrectionPhi_Epair(i, npar)
            phis.append(phi.copy())

        results[direction] = dict(
            nbatch=nbatch, Eref=Eref, Ebase=Ebase, weights=weights,
            npar=npar, ATWA=ATWA, ATWb=ATWb, sumWB2=sumWB2,
            ATWA2=ATWA2, ATWb2=ATWb2, sumWB2_2=sumWB2_2,
            phis=phis, xyz=xyz, E_shifted=E_shifted
        )
    except Exception as e:
        restore_cpp()
        print(f'{direction}: EXCEPTION: {e}')
        import traceback; traceback.print_exc()
        continue
    restore_cpp()

os.close(devnull_fd)

for direction, r in results.items():
    print(f'\n=== Direction: {direction} ({r["xyz"]}) ===')
    Eref, Ebase = r['Eref'], r['Ebase']
    w = r['weights']
    print(f'  nbatch={r["nbatch"]}')
    print(f'  Eref(shifted): min={Eref.min():.6f} max={Eref.max():.6f} n_nan={np.isnan(Eref).sum()}')
    print(f'  Ebase: min={Ebase.min():.6f} max={Ebase.max():.6f} n_nan={np.isnan(Ebase).sum()}')
    print(f'  residual (Eref-Ebase): min={(Eref-Ebase).min():.6f} max={(Eref-Ebase).max():.6f}')
    print(f'  weights: min={w.min():.6f} max={w.max():.6f} n_nan={np.isnan(w).sum()} n_zero={(w==0).sum()}')
    print(f'  npar={r["npar"]}')
    print(f'  sumWB2 (before evaluate)={r["sumWB2"]}')
    print(f'  sumWB2 (after evaluate) ={r["sumWB2_2"]}')
    print(f'  ATWA (after evaluate) has NaN: {np.isnan(r["ATWA2"]).any()}')
    print(f'  ATWb (after evaluate) has NaN: {np.isnan(r["ATWb2"]).any()}')
    ATWA, ATWb = r['ATWA'], r['ATWb']
    print(f'  ATWA:')
    print(f'    {ATWA}')
    print(f'  ATWb: {ATWb}')
    print(f'  ATWA has NaN: {np.isnan(ATWA).any()}')
    print(f'  ATWb has NaN: {np.isnan(ATWb).any()}')
    if not np.isnan(ATWA).any():
        sv = np.linalg.svd(ATWA, compute_uv=False)
        print(f'  ATWA singular values: {sv}')
        print(f'  condition number: {sv[0]/sv[-1]:.6e}')
        try:
            sol = np.linalg.solve(ATWA, ATWb)
            print(f'  solution: {sol}')
        except Exception as e:
            print(f'  solve failed: {e}')
    print(f'  --- phi check (first 10 samples) ---')
    for i in range(min(10, len(r['phis']))):
        phi = r['phis'][i]
        print(f'  samp {i}: phi={phi}  Eref={Eref[i]:.6f} Ebase={Ebase[i]:.6f} w={w[i]:.6f} b={Eref[i]-Ebase[i]:.6f}')
