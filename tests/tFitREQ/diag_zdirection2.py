#!/usr/bin/env python3
"""Diagnostic: reproduce GUI flow exactly — load, evaluate, then fit."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from pyBall import FitREQ as fit
from fitreq_backend import FitReqSession, compute_fit_weights, ev2kcal, parse_dof_file

data_dir = '/home/prokop/Desktop/CARBSIS/PEOPLE/Paolo/HbondFit_small_mols_2025_08_15/confs/wb97m-split/'
dof_path = os.path.join(os.path.dirname(__file__), 'dofSelection_H2O_MorseSR.dat')

devnull_fd = os.open('/dev/null', os.O_WRONLY)
saved_fd = os.dup(1)

def suppress_cpp():
    os.dup2(devnull_fd, 1)

def restore_cpp():
    os.dup2(saved_fd, 1)

kcal2eV = 1.0 / ev2kcal

for direction in ['y', 'z']:
    xyz = f'H2O-A1_H2O-D1-{direction}.xyz'
    xyz_path = os.path.join(data_dir, xyz)
    if not os.path.exists(xyz_path):
        print(f'{direction}: file not found')
        continue

    suppress_cpp()
    try:
        if direction != 'y':
            fit.clearSamples()
        session = FitReqSession(xyz_path, dof_path)

        # Read DOF file to get initial type params (like GUI spin boxes)
        dof_data = parse_dof_file(dof_path)
        # Build type_params from present types + DOF data
        present = session.get_present_types()
        type_params = {}
        for t in present:
            ityp = t['ityp']
            name = t['name']
            # Find matching DOF entry
            reqh = t['REQH']  # [R, E, Q, H]
            type_params[ityp] = list(reqh)

        # Step 1: evaluate (like do_evaluate_and_plot)
        # But first, check Ebase for specific samples BEFORE evaluate
        pre_ebase_101 = fit.evalSampleBaseAtoms(101)
        pre_ebase_545 = fit.evalSampleBaseAtoms(545)
        print(f'  BEFORE evaluate: Ebase[101]={pre_ebase_101} Ebase[545]={pre_ebase_545}')

        fit.setGlobalParams(kMorse=1.7, Lepairs=1.5)
        Gm = session.evaluate(type_params, kMorse=1.7, Lepairs=1.5)

        # Check Ebase AFTER evaluate
        post_ebase_101 = fit.evalSampleBaseAtoms(101)
        post_ebase_545 = fit.evalSampleBaseAtoms(545)
        print(f'  AFTER evaluate:  Ebase[101]={post_ebase_101} Ebase[545]={post_ebase_545}')

        # Step 2: fit (like run_fit_epairs)
        fit.setEpairBasis(2, 2)  # polyGauss, npow=2
        fit.setEpairPowScheme(0)
        fit.setLinearEpairCutoff(4.0)
        fit.setGlobalParams(kMorse=1.7, Lepairs=1.5)
        fit.setFilter(EmodelCut=115.0*kcal2eV, EmodelCutStart=46.0*kcal2eV,
                      ListOverRepulsive=-1, PrintOverRepulsive=-1, DiscardOverRepulsive=-1)

        E_shifted = session.get_shifted_energies()
        weights = compute_fit_weights(E_shifted, kT=1.0*kcal2eV, E_clamp_start=3.0*kcal2eV, E_clamp_max=5.0*kcal2eV)
        fit.setWeights(weights)

        # Check typeREQs before fit
        tr = fit.typeREQs
        nbatch = fit.nbatch

        # Check Ebase for a few samples
        Ebase_samples = np.array([fit.evalSampleBaseAtoms(i) for i in range(min(5, nbatch))])
        Eref_samples = E_shifted[:min(5, nbatch)]

        # Check ALL samples for NaN in Ebase
        Ebase_all = np.array([fit.evalSampleBaseAtoms(i) for i in range(nbatch)])
        nan_mask = np.isnan(Ebase_all)
        nan_idxs = np.where(nan_mask)[0]
        print(f'  Ebase_all: n_nan={nan_mask.sum()} nan_idxs={nan_idxs[:20]}')

        # Investigate NaN samples — check for atom overlaps (r=0 → Coulomb division by zero)
        for idx in nan_idxs[:5]:
            layout = fit.getSampleLayout(idx, 20)
            pos = layout['pos']
            nat = layout['natoms']
            n0 = layout['n0']
            print(f'  NaN sample {idx}: natoms={nat} n0={n0}')
            print(f'    atypes={layout["atype"][:nat]}')
            # Check cross-fragment distances (i0..nat-1 vs 0..n0-1)
            i0 = n0
            for ii in range(i0, nat):
                for jj in range(0, n0):
                    r = np.linalg.norm(pos[ii] - pos[jj])
                    if r < 0.1:
                        ai, aj = layout["atype"][ii], layout["atype"][jj]
                        print(f'    CLOSE: atoms {ii}(t={ai}) vs {jj}(t={aj}) r={r:.6f}')
            # Also check epair positions (fillTempArrays modifies them)
            # Epair atoms have host[i] >= 0
            dirs = layout['dirs']
            bs = layout['bs']
            for j in range(layout['nep']):
                iE = bs[j][1]
                iX = bs[j][0]
                d = dirs[j]
                dnorm = np.linalg.norm(d)
                print(f'    epair {iE}(t={layout["atype"][iE]}) host={iX}(t={layout["atype"][iX]}) dir={d} |dir|={dnorm:.6f}')
                # Check if dir has NaN
                if np.any(np.isnan(d)):
                    print(f'      *** dir has NaN! ***')
                # Compute epair position
                lep = 1.5  # Lepairs
                epos = pos[iX] + d * lep
                print(f'      host pos={pos[iX]} epair pos={epos}')
                # Check distance from epair to all cross-fragment real atoms
                for kk in range(nat):
                    if kk == iE or layout['host'][kk] >= 0:
                        continue  # skip self and other epairs
                    # Only check cross-fragment
                    if (kk >= n0 and iE < n0) or (kk < n0 and iE >= n0):
                        r = np.linalg.norm(epos - pos[kk])
                        if r < 0.1 or np.isnan(r):
                            print(f'      CLOSE/NaN: epair {iE} vs atom {kk}(t={layout["atype"][kk]}) r={r}')

        # Check sample Energy (ref) for NaN
        # samples[isamp]->Energy is the reference energy stored in C++
        # We can check via Erefs_raw
        Eref_all = E_shifted[:nbatch]
        nan_ref = np.where(np.isnan(Eref_all))[0]
        print(f'  Eref_all: n_nan={len(nan_ref)} nan_idxs={nan_ref[:20]}')

        # Check which samples have NaN in b = Eref - Ebase
        b_all = Eref_all - Ebase_all
        nan_b = np.where(np.isnan(b_all))[0]
        print(f'  b_all: n_nan={len(nan_b)} nan_idxs={nan_b[:20]}')

        # For first few NaN samples, check details
        for idx in nan_b[:5]:
            print(f'  NaN sample {idx}: Eref={Eref_all[idx]:.6f} Ebase={Ebase_all[idx]:.6f} w={weights[idx]:.6f}')

        # Build normal equations
        ATWA, ATWb, sumWB2 = fit.buildNormalEqs_Epair()
        npar = ATWA.shape[0]

        restore_cpp()

        print(f'\n=== Direction: {direction} ===')
        print(f'  nbatch={nbatch}')
        print(f'  typeREQs (epair types):')
        for t in present:
            if 'E' in t['name']:
                print(f'    {t["name"]} (type {t["ityp"]}): R={tr[t["ityp"]][0]:.3f} E={tr[t["ityp"]][1]:.3f} Q={tr[t["ityp"]][2]:.3f} H={tr[t["ityp"]][3]:.3f}')
        print(f'  Ebase (first 5): {Ebase_samples}')
        print(f'  Eref  (first 5): {Eref_samples}')
        print(f'  weights: min={weights.min():.6f} max={weights.max():.6f} n_nan={np.isnan(weights).sum()} n_zero={(weights==0).sum()}')
        print(f'  npar={npar}')
        print(f'  sumWB2={sumWB2}')
        print(f'  ATWA has NaN: {np.isnan(ATWA).any()}')
        print(f'  ATWb has NaN: {np.isnan(ATWb).any()}')
        if not np.isnan(ATWA).any():
            sv = np.linalg.svd(ATWA, compute_uv=False)
            print(f'  ATWA singular values: {sv}')
            try:
                sol = np.linalg.solve(ATWA, ATWb)
                print(f'  solution: {sol}')
            except Exception as e:
                print(f'  solve failed: {e}')

    except Exception as e:
        restore_cpp()
        print(f'{direction}: EXCEPTION: {e}')
        import traceback; traceback.print_exc()
        continue

os.close(devnull_fd)
