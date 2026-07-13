# Debug Report: Linear Fit Weighted Error Discrepancy

**Date:** 2026-07-13
**Files modified:**
- `cpp/molecular/FitREQ.h`
- `tests/tFitREQ/verify_consistency.py` (created)
- `tests/tFitREQ/diagnose_fit.py` (updated)

## Problem Summary

The linear least squares epair fit did not minimize the weighted error as expected. After fitting, the weighted error **increased** by 56% instead of decreasing. The fit was mathematically correct (high R², low RSS for its own objective), but applying the coefficients to the model made the error worse.

## Root Causes

Three distinct structural bugs were found, all causing the fitting objective to differ from the model evaluation:

### 1. Dual Basis Function Implementations (Power Mismatch)

**Location:** `Basis_EpairPolyExp::evalEpair` / `Basis_EpairPolyGauss::evalEpair` vs `getEpairSR()` in `cpp/molecular/FitREQ.h`

**Mechanism:**
- The fitting pipeline used `Basis_EpairPolyExp/PolyGauss` structs to evaluate basis functions.
- The model evaluation used `getEpairSR()`.
- The structs started at power 1: `fp = f` (first basis function = f¹)
- `getEpairSR` started at power 2: `fp = f*f` (first basis function = f²)
- The fit optimized `Σ c_p · f^(p+1)` but the model evaluated `Σ c_p · f^(p+2)`.
- Same coefficients, different functions → coefficients that minimize the fit objective increase the model error.

**Fix:** Eliminated the `Basis_Epair*` structs from the fitting pipeline. `evalSampleCorrectionPhi()` now calls `getEpairSR()` with zero coefficients to extract basis values `φ_p(r)`. Single source of truth.

### 2. Epair–Epair Interactions in Model but Not in Fit

**Location:** `evalExampleDerivs_LJQH2_SR`, `evalExampleDerivs_LJr8QH2_SR`, `evalExampleDerivs_MorseQ_SR` in `cpp/molecular/FitREQ.h`

**Mechanism:**
- In the `_SR` functions, the branching was:
  ```cpp
  if( bEpi ){           // fires when BOTH i and j are epairs!
      Eij += getEpairSR( r, REQi.array, H, dEdcoef );
  }else if( bEpj ){ ... }
  else { /* Morse */ }
  ```
- When both atoms are epairs, `bEpi=true` so the first branch fires, computing `getEpairSR` for an epair–epair pair.
- But `evalSampleCorrectionPhi` skips epair–epair pairs: `if(bEpi==bEpj) continue`.
- Result: `Emodel` includes epair–epair SR energy that `Ebase + phi^T x` does not account for.
- `max|diff|` in consistency check was ~0.15 eV (should be ~1e-15).

**Fix:** Changed `if(bEpi)` to `if(bEpi && !bEpj)` and `else if(bEpj)` to `else if(bEpj && !bEpi)` in all three `_SR` functions. Epairs now interact only with real atoms, never with each other.

### 3. Per-Pair Columns vs Per-Type Parameters

**Location:** `buildPairFits()` and `evalSampleCorrectionPhi()` in `cpp/molecular/FitREQ.h`, `_apply_epair_solution()` in `gui_fitreq_pg.py`

**Mechanism:**
- `buildPairFits()` assigned a separate column block for each `(epairType, atomType)` pair.
- For type E interacting with 8 atom types, this produced 8 × npow = 16 columns.
- The fit solved for 16 (or 32 with E_h) coefficients.
- But the model only has npow = 2 coefficients per epair type (4 total).
- The GUI's `_apply_epair_solution()` **averaged** 8 per-pair coefficients into 1 per-type coefficient — a lossy projection that destroyed the optimization's optimality.

**Fix:**
- `buildPairFits()` now assigns columns **per epair type** (not per pair): `pairFits[te*ntype+te]`.
- `evalSampleCorrectionPhi()` **accumulates** basis values from all atom types into the same epair-type column block.
- The fit directly solves for the per-type coefficients the model uses. No averaging needed.
- `npar` went from 32 to 4 (for 2 epair types × npow=2).

## Also Fixed: evalSampleBaseAtoms Consistency

**Location:** `evalSampleBaseAtoms()` in `cpp/molecular/FitREQ.h`

**Before:** Used `atoms->charge[i]` directly and `atoms->apos[j]` for positions, skipping all epairs. This didn't match `evalSample()` which uses `fillTempArrays()` for charges and positions (including epair charge redistribution to host atoms).

**After:** Now calls `fillTempArrays()` for charges and positions, and includes epair–real Coulomb interactions (but not Morse, which is only for real–real pairs). This ensures `Ebase` matches the non-correction part of `Emodel` exactly.

## Diagnostic Tools Created

### `verify_consistency.py`
Checks that `Emodel = Ebase + phi^T x` holds to machine precision. Runs with non-zero coefficients to verify the identity holds beyond the trivial zero-coefficient case.

**Output after fix:**
```
max|diff|     = 1.776357e-15
mean|diff|    = 4.018613e-16
```

### `diagnose_fit.py` (updated)
Headless script that runs the full fitting pipeline, applies the solution, and produces diagnostic plots matching the GUI output. Reports weighted and unweighted errors before and after fit.

**Output after fix:**
```
Before fit:  Σ|error|=524.49  Σ|w·error|=231.42  RMSD=5.31e-02 eV
After fit:   Σ|error|=205.52  Σ|w·error|=29.89   RMSD=3.10e-02 eV
Improvement: Σ|w·error| +87.1%  RMSD +41.6%
```

## Verification

1. **Consistency check:** `max|diff| = 1.78e-15` (machine precision) — `Emodel = Ebase + phi^T x` holds exactly.
2. **Parity tests:** All 7 tests in `test_linear_epair_headless.py` pass.
3. **Weighted error reduction:** 87.1% improvement in `Σ|w·error|` after fit (was: 56% worsening).
4. **GUI verification:** User ran `run_gui.sh` and confirmed the fit works interactively. Multiple fits with different cutoff radii all produce reasonable coefficients and error reduction.

## Key Takeaways

1. **Single source of truth:** Never implement the same mathematical function in two places. If fitting and evaluation use different implementations, they will drift.
2. **Consistency check first:** Before debugging weights or regularization, verify that `Emodel = Ebase + phi^T x` holds. If it doesn't, no amount of weight tuning will fix the fit.
3. **Match unknowns to parameters:** The number of unknowns in the linear system must equal the number of free parameters in the model. Averaging is a hack, not a fix.
4. **Skip epair–epair everywhere:** The skip must be consistent across model evaluation, baseline energy, and basis vector evaluation. Any inconsistency breaks the identity.
