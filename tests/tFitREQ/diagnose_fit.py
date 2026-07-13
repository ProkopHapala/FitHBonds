#!/usr/bin/python3 -u
"""Diagnostic script: run linear epair fit and produce matplotlib PNG plots.

Plots Reference, Model (before fit), Model (after fit), Difference (before), Difference (after),
Weights, and per-sample error comparison. Prints diagnostic statistics.

Usage:
  cd tests/tFitREQ
  python3 diagnose_fit.py [--data-dir /path/to/data] [--dof typeParams.dat]
"""
import sys, os, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from pyBall import FitREQ as fit

from fitreq_backend import (
    FitReqSession, shift_grid, polar_to_cartesian, ev2kcal,
    compute_fit_weights,
)
from linear_fit import linear_solve, rss_from_normal_eqs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='.')
    ap.add_argument('--dof', default='typeParams.dat')
    ap.add_argument('--kT', type=float, default=5.0, help='Boltzmann kT in kcal/mol')
    ap.add_argument('--clamp-start', type=float, default=3.0, help='Clamp start in kcal/mol')
    ap.add_argument('--clamp-max', type=float, default=5.0, help='Clamp max in kcal/mol')
    ap.add_argument('--prior', type=float, default=0.01)
    ap.add_argument('--max-coef', type=float, default=10.0)
    ap.add_argument('--basis', default='polyGauss', choices=['polyExp','polyGauss','smoothstep'])
    ap.add_argument('--npow', type=int, default=2)
    ap.add_argument('--rc', type=float, default=4.0)
    ap.add_argument('--pow-doubling', action='store_true', help='Use doubling powers 2,4,8,16... instead of sequential 2,3,4,5...')
    ap.add_argument('--kMorse', type=float, default=1.7)
    ap.add_argument('--Lepairs', type=float, default=1.5)
    ap.add_argument('--xyz', default=None, help='Specific XYZ file (default: first in data dir)')
    ap.add_argument('--fit-types', default='E', help='Comma-separated type names to fit')
    ap.add_argument('-o', '--output', default='diagnose_fit.png')
    args = ap.parse_args()

    # Find xyz file
    if args.xyz:
        xyz_path = args.xyz if os.path.isabs(args.xyz) else os.path.join(args.data_dir, args.xyz)
    else:
        xyz_files = [f for f in os.listdir(args.data_dir) if f.endswith('.xyz')]
        if not xyz_files:
            print(f"No .xyz files in {args.data_dir}")
            sys.exit(1)
        xyz_path = os.path.join(args.data_dir, xyz_files[0])
    # Try local dir first for dof file, then data dir
    if os.path.exists(args.dof):
        dof_path = args.dof
    else:
        dof_path = os.path.join(args.data_dir, args.dof)
    print(f"Loading: xyz={xyz_path} dof={dof_path}")

    session = FitReqSession(xyz_path, dof_path)

    # Basis setup
    basis_map = {'polyExp': 1, 'polyGauss': 2, 'smoothstep': 3}
    ibasis = basis_map[args.basis]
    fit.setEpairBasis(ibasis, args.npow)
    fit.setEpairPowScheme(1 if args.pow_doubling else 0)
    fit.setLinearEpairCutoff(args.rc)
    fit.setGlobalParams(kMorse=args.kMorse, Lepairs=args.Lepairs)

    # Print type info
    print("\n--- Present types ---")
    for tinfo in session.get_present_types():
        print(f"  type {tinfo['ityp']:3d} {tinfo['name']:8s} REQH={tinfo['REQH']}")

    # Evaluate model BEFORE fit (epair params are already zeroed in _load_system)
    type_params_before = {}
    for tinfo in session.get_present_types():
        ityp = tinfo['ityp']
        type_params_before[ityp] = list(tinfo['REQH'])
    Gm_before = session.evaluate(type_params_before, kMorse=args.kMorse, Lepairs=args.Lepairs)

    # Compute weights — GUI values in kcal/mol, convert to eV for compute_fit_weights
    kcal2eV = 1.0 / ev2kcal
    kT_eV = args.kT * kcal2eV
    cs_eV = args.clamp_start * kcal2eV
    cm_eV = args.clamp_max * kcal2eV
    E_shifted = session.get_shifted_energies()
    weights = compute_fit_weights(E_shifted, kT=kT_eV, E_clamp_start=cs_eV, E_clamp_max=cm_eV)
    w_norm = weights / weights.max()  # normalize so max=1.0 (matching GUI)
    fit.setWeights(weights)
    print(f"\nWeights: kT={kT_eV:.4f}eV clamp=[{cs_eV:.4f},{cm_eV:.4f}]eV min={weights.min():.4e} max={weights.max():.4e} mean={weights.mean():.4e}")

    # Build normal equations
    ATWA, ATWb, sumWB2 = fit.buildNormalEqs_Epair()
    npar = ATWb.size
    if npar == 0:
        print("No epair pairs found!")
        sys.exit(1)

    mapping = fit.getPairFitsMapping()
    print(f"\nNormal equations: npar={npar} sumWB2={sumWB2:.6e}")
    print("Column mapping (te, ta, col):")
    for te, ta, col in mapping:
        te_name = fit.getAtomTypeName(te)
        ta_name = fit.getAtomTypeName(ta)
        print(f"  te={te:3d}({te_name:8s}) ta={ta:3d}({ta_name:8s}) col={col}")

    # Type selection
    selected_types = None
    if args.fit_types.lower() != 'all':
        name_to_idx = {t['name']: t['ityp'] for t in session.get_present_types()}
        selected_types = set()
        for tok in args.fit_types.split(','):
            tok = tok.strip()
            if tok.isdigit():
                selected_types.add(int(tok))
            elif tok in name_to_idx:
                selected_types.add(name_to_idx[tok])
            else:
                print(f"  WARNING: type '{tok}' not found")

    # Build column mask — only include columns where the epair type is selected
    epair_types = set()
    for tinfo in session.get_present_types():
        if 'E' in tinfo['name'] or 'epair' in tinfo['name'].lower():
            epair_types.add(tinfo['ityp'])

    if selected_types is not None:
        mask = np.zeros(npar, dtype=bool)
        for te, ta, col in mapping:
            epair_te = te if te in epair_types else (ta if ta in epair_types else None)
            if epair_te is not None and epair_te in selected_types:
                mask[col:col+args.npow] = True
        nfit = int(mask.sum())
        print(f"\nSelected types: {args.fit_types} → nfit={nfit}/{npar} columns")
        if nfit == 0:
            print("No columns match selection — parameters unchanged.")
            # Skip fit, just evaluate before/after (identical)
            mask = None
            ATWA_sub = ATWA
            ATWb_sub = ATWb
            nfit = npar
            x_sub = np.zeros(npar)
            x_full = np.zeros(npar)
            # Skip solving
        else:
            ATWA_sub = ATWA[np.ix_(mask, mask)]
            ATWb_sub = ATWb[mask]
    else:
        mask = None
        ATWA_sub = ATWA
        ATWb_sub = ATWb
        nfit = npar
        print(f"\nFitting all {npar} columns")

    # Solve (skip if no columns were selected)
    if nfit > 0 and (mask is not None or selected_types is None):
        sol = linear_solve(ATWA_sub, ATWb_sub, prior=args.prior)
        x_sub = sol['x']
        n_clipped = int(np.sum(np.abs(x_sub) > args.max_coef))
        if n_clipped > 0:
            x_sub = np.clip(x_sub, -args.max_coef, args.max_coef)
            print(f"  Clipped {n_clipped} coefficients to ±{args.max_coef}")

        rss_info = rss_from_normal_eqs(x_sub, ATWA_sub, ATWb_sub, sumWB2, nfit)
        print(f"\n--- Fit results ---")
        print(f"  RSS={rss_info['rss']:.6e}  R²={1.0 - rss_info['rss']/sumWB2:.6f}")
        print(f"  x_sub = {x_sub}")

        # Expand to full vector
        if mask is not None:
            x_full = np.zeros(npar)
            x_full[mask] = x_sub
        else:
            x_full = x_sub
    else:
        print("\n--- No fit performed (no columns selected) ---")
        x_full = np.zeros(npar)

    # Print per-pair coefficients
    print("\n--- Per-pair coefficients ---")
    for te, ta, col in mapping:
        te_name = fit.getAtomTypeName(te)
        ta_name = fit.getAtomTypeName(ta)
        coefs = x_full[col:col+args.npow]
        if te_name.startswith('E') or 'epair' in te_name.lower():
            print(f"  {te_name:8s}-{ta_name:8s}: coefs={coefs}")

    # Apply solution to epair types only (average across atom types)
    # Only apply to epair types that were selected for fitting
    type_params_after = {k: list(v) for k, v in type_params_before.items()}
    te_cols = {}
    for te, ta, col in mapping:
        epair_te = te if te in epair_types else (ta if ta in epair_types else None)
        if epair_te is None: continue
        if selected_types is not None and epair_te not in selected_types: continue
        if epair_te not in te_cols: te_cols[epair_te] = []
        te_cols[epair_te].append((col, col+args.npow))
    print("\n--- Applying to epair types ---")
    if not te_cols:
        print("  No epair types selected — parameters unchanged.")
    for te, col_ranges in te_cols.items():
        coefs = np.zeros(args.npow)
        for (s, e) in col_ranges:
            coefs += x_full[s:e]
        coefs /= len(col_ranges)
        name = fit.getAtomTypeName(te)
        print(f"  {name} (type {te}): coefs={coefs}")
        if te in type_params_after:
            for p in range(min(args.npow, 4)):
                type_params_after[te][p] = float(coefs[p])

    # Evaluate model AFTER fit
    Gm_after = session.evaluate(type_params_after, kMorse=args.kMorse, Lepairs=args.Lepairs)

    # Compute grids (all in kcal/mol, matching GUI)
    GRS_shifted, ref_shift = shift_grid(session.Gref)
    fac = ev2kcal
    GRS = GRS_shifted * fac
    GMS_before = (Gm_before - ref_shift) * fac
    GMS_after = (Gm_after - ref_shift) * fac

    # Grid-level errors (kcal/mol)
    D_before = GMS_before - GRS  # signed difference
    D_after = GMS_after - GRS

    # Weighted error grid (matching GUI: |w·error| with normalized weights)
    W_grid = session.get_weight_grid(w_norm)
    Werr_before = np.abs(D_before) * W_grid
    Werr_after = np.abs(D_after) * W_grid

    # Totals (matching GUI: nansum of |error| and |w·error|)
    total_err_before = float(np.nansum(np.abs(D_before)))
    total_err_after = float(np.nansum(np.abs(D_after)))
    total_werr_before = float(np.nansum(Werr_before))
    total_werr_after = float(np.nansum(Werr_after))

    # Per-sample errors (eV, for backward compat diagnostics)
    E_ref_flat = session.Gref[session.seq[:, 0], session.seq[:, 1]]
    E_model_before = Gm_before[session.seq[:, 0], session.seq[:, 1]] - ref_shift
    E_model_after = Gm_after[session.seq[:, 0], session.seq[:, 1]] - ref_shift
    err_before = E_ref_flat - E_model_before
    err_after = E_ref_flat - E_model_after
    rmsd_before = np.sqrt(np.mean(err_before**2))
    rmsd_after = np.sqrt(np.mean(err_after**2))

    print(f"\n--- Diagnostics (kcal/mol) ---")
    print(f"  Before fit:  Σ|error|={total_err_before:.4f}  Σ|w·error|={total_werr_before:.4f}  RMSD={rmsd_before:.6e} eV")
    print(f"  After fit:   Σ|error|={total_err_after:.4f}  Σ|w·error|={total_werr_after:.4f}  RMSD={rmsd_after:.6e} eV")
    print(f"  Improvement: Σ|w·error| {((total_werr_before-total_werr_after)/total_werr_before*100):+.1f}%  RMSD {((rmsd_before-rmsd_after)/rmsd_before*100):+.1f}%")

    # Check if fit made things worse
    if total_werr_after > total_werr_before:
        print(f"  *** WARNING: Fit made Σ|w·error| WORSE by {((total_werr_after-total_werr_before)/total_werr_before*100):.1f}% ***")
    if rmsd_after > rmsd_before:
        print(f"  *** WARNING: Fit made RMSD WORSE by {((rmsd_after-rmsd_before)/rmsd_before*100):.1f}% ***")

    # Print type params before/after
    print(f"\n--- Type params comparison ---")
    for tinfo in session.get_present_types():
        ityp = tinfo['ityp']
        name = tinfo['name']
        before = type_params_before[ityp]
        after = type_params_after[ityp]
        changed = any(abs(b-a) > 1e-10 for b, a in zip(before, after))
        flag = " *** CHANGED" if changed else ""
        print(f"  {name:8s} (type {ityp:3d}): before={before} after={after}{flag}")

    # ── Plots (matching GUI: 3 rows × 3 cols) ──
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))

    # Common color limits for energy plots (same as GUI: use ref Emin)
    Emin = float(np.nanmin(GRS))
    vmax = abs(Emin) * 1.2
    vmin = -vmax

    # Row 1: Reference, Model before, Model after (seismic, same scale)
    im = axes[0,0].imshow(GRS, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax)
    axes[0,0].set_title('Reference (kcal/mol)')
    plt.colorbar(im, ax=axes[0,0])

    im = axes[0,1].imshow(GMS_before, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax)
    axes[0,1].set_title('Model BEFORE (kcal/mol)')
    plt.colorbar(im, ax=axes[0,1])

    im = axes[0,2].imshow(GMS_after, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax)
    axes[0,2].set_title('Model AFTER (kcal/mol)')
    plt.colorbar(im, ax=axes[0,2])

    # Row 2: Difference (signed), Weights (normalized [0,1]), Weighted Error after
    dmax = max(abs(float(np.nanmin(D_before))), abs(float(np.nanmax(D_before))), 1e-10)
    im = axes[1,0].imshow(D_before, aspect='auto', cmap='seismic', vmin=-dmax, vmax=dmax)
    axes[1,0].set_title(f'Difference BEFORE (kcal/mol)')
    plt.colorbar(im, ax=axes[1,0])

    im = axes[1,1].imshow(D_after, aspect='auto', cmap='seismic', vmin=-dmax, vmax=dmax)
    axes[1,1].set_title(f'Difference AFTER (kcal/mol)')
    plt.colorbar(im, ax=axes[1,1])

    # Weights: normalized to [0,1], fixed colorscale [0.0, 1.0] (matching GUI)
    im = axes[1,2].imshow(W_grid, aspect='auto', cmap='magma', vmin=0.0, vmax=1.0)
    axes[1,2].set_title('Weights (normalized)')
    plt.colorbar(im, ax=axes[1,2])

    # Row 3: |Error| before, |Error| after, |w·Error| after (magma, sequential)
    E_before_grid = np.abs(D_before)
    E_after_grid = np.abs(D_after)
    emax = max(float(np.nanmax(E_before_grid)), 1e-10)

    im = axes[2,0].imshow(E_before_grid, aspect='auto', cmap='magma', vmin=0, vmax=emax)
    axes[2,0].set_title(f'|Error| BEFORE  Σ={total_err_before:.2f} kcal/mol')
    plt.colorbar(im, ax=axes[2,0])

    im = axes[2,1].imshow(E_after_grid, aspect='auto', cmap='magma', vmin=0, vmax=emax)
    axes[2,1].set_title(f'|Error| AFTER  Σ={total_err_after:.2f} kcal/mol')
    plt.colorbar(im, ax=axes[2,1])

    # Weighted error after (matching GUI: |w·error| with normalized weights)
    werr_max = max(float(np.nanmax(Werr_after)), 1e-10)
    im = axes[2,2].imshow(Werr_after, aspect='auto', cmap='magma', vmin=0, vmax=werr_max)
    axes[2,2].set_title(f'|w·Error| AFTER  Σ={total_werr_after:.2f} kcal/mol')
    plt.colorbar(im, ax=axes[2,2])

    fig.suptitle(f'Fit diagnostic: basis={args.basis} npow={args.npow} rc={args.rc} kMorse={args.kMorse} Lepairs={args.Lepairs}\n'
                 f'kT={args.kT} clamp=[{args.clamp_start},{args.clamp_max}] kcal/mol  fit_types={args.fit_types}  '
                 f'Σ|w·err|: {total_werr_before:.2f}→{total_werr_after:.2f}',
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    print(f"\nSaved plot to {args.output}")

if __name__ == '__main__':
    main()
