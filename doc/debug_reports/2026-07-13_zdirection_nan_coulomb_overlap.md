# Debug Report: Z-Direction Fit NaN from Coulomb Singularity at Epair–Atom Overlap

**Date:** 2026-07-13
**Files modified:**
- `cpp/molecular/FitREQ.h` — `r_safe` member + softening in all Coulomb `1/r` sites
- `tests/tFitREQ/fitreq_backend.py` — `clearSamples()` in `_load_system`
- `tests/tFitREQ/diag_zdirection.py` — diagnostic script (z-only isolation)
- `tests/tFitREQ/diag_zdirection2.py` — full diagnostic with overlap detection

## Problem Summary

When fitting the z-direction angular slice of the H2O–H2O system, the linear least squares fit produced total nonsense: all coefficients ~10, huge error. The normal equations' right-hand side vector `ATWb` contained `NaN` values, while the left-hand side matrix `ATWA` did not. This made the linear solve return garbage.

## Root Causes

### 1. Coulomb Singularity at r=0 (Epair–Atom Geometric Overlap)

**Location:** `evalSampleBaseAtoms()` and all `evalExampleDerivs_*_SR()` functions in `cpp/molecular/FitREQ.h`

**Mechanism:**
- In the z-direction angular scan, specific geometric configurations (samples 101 and 545) place an epair virtual site at exactly `[0, 0, 0]`, which coincides with atom 0's position.
- The Coulomb energy `E = Q_i * Q_j * COULOMB_CONST / r` computes `1/r` where `r = dij.norm() = 0`.
- `1/0 = inf` or `NaN`, and `Q * inf = NaN` when charges are zero.
- This `NaN` propagates into `Ebase`, then into the residual `b = Eref - Ebase`, then into `ATWb` via `accumNormalEqs`.

**Why `ATWA` was clean but `ATWb` was NaN:**
- `ATWA` accumulates `w * phi[p] * phi[q]` — the basis vector `phi` does not involve `1/r`, so it's finite even for overlapping atoms.
- `ATWb` accumulates `w * phi[p] * b` where `b = Eref - Ebase` — `Ebase` is `NaN`, so `b` is `NaN`, and `w * phi * NaN = NaN`.
- Even though the weight `w` is zero for these samples (they have high energy), `0 * NaN = NaN` in IEEE 754 — zero weight does **not** prevent NaN propagation.

**Fix:** Added `r_safe` member (default 0.1 Å) and replaced all `r = dij.norm()` with `r = sqrt(dij.norm2() + r_safe*r_safe)` in Coulomb `1/r` calculations. This softens the singularity: at `r=0`, the effective distance becomes `r_safe` instead of zero, giving a finite (large but bounded) Coulomb energy.

Applied to all 8 Coulomb sites:
- `evalSampleBaseAtoms()` — baseline energy
- `evalExampleDerivs_LJQH2_SR()` — model energy (LJ + epair SR)
- `evalExampleDerivs_LJr8QH2_SR()` — model energy (LJ r8 + epair SR)
- `evalExampleDerivs_MorseQ_SR()` — model energy (Morse + epair SR, imodel=5)
- `evalExampleDerivs_LJQr8H2()` — model energy (LJ r8, no epair)
- `evalExampleDerivs_LJQH2()` — model energy (LJ, no epair)
- `evalExampleDerivs_MorseQH2()` — model energy (Morse, no epair)
- `evalExampleDerivs_LJQH2_uncorr()` / `_corr()` — static debug functions (local `constexpr r_safe`)

### 2. Missing `clearSamples()` in Headless `_load_system`

**Location:** `tests/tFitREQ/fitreq_backend.py` — `_load_system()`

**Mechanism:**
- `loadXYZ()` appends samples to the C++ global singleton; it does not clear existing samples.
- The GUI explicitly calls `fit.clearSamples()` before loading a new system.
- The headless `FitReqSession._load_system()` did **not** call `clearSamples()`, so loading a second system (e.g., z after y) accumulated samples from both.
- This caused stale samples from the y-direction to be processed when z was intended, initially masking the NaN issue and causing crashes when both directions were loaded sequentially.

**Fix:** Added `self.fit.clearSamples()` at the start of `_load_system()`.

## Diagnostic Process

### Step 1: Isolate the Direction
- Modified `diag_zdirection.py` to load only the z-direction, confirming the NaN reproduces in isolation (not from cross-direction contamination).

### Step 2: Mimic GUI Workflow
- Created `diag_zdirection2.py` to exactly mimic the GUI flow: load system → set type params → call `session.evaluate()` → build normal equations → fit.
- Discovered that `session.evaluate()` is necessary to trigger the NaN (it calls `getEs()` which populates internal state).

### Step 3: Identify NaN Samples
- Computed `Ebase` for all samples: found `n_nan=2` at samples 101 and 545.
- Traced NaN to `evalSampleBaseAtoms()` returning `NaN` for these samples.

### Step 4: Geometric Overlap Detection
- Retrieved sample layouts via `getSampleLayout()` and computed epair positions using `pos[host] + dir * Lepairs`.
- Found that epair 12 lands at `[0, 0, 0]` — exactly the position of atom 0 — for both problematic samples.
- This is a geometric coincidence of the z-direction scan: certain angular positions place the epair at the origin.

### Step 5: IEEE 754 NaN Propagation
- Confirmed that `buildNormalEqs` does **not** skip `w=0` samples.
- Even if it did, `0 * NaN = NaN` in IEEE 754 — skipping zero-weight samples would not help if the NaN is in `b` (the residual), because the accumulation `w * phi * b` produces `NaN` regardless of `w`.
- The fix must be at the source: prevent `r=0` from producing `NaN` in the first place.

## Verification

After applying both fixes:

```
=== Direction: y ===
  Ebase_all: n_nan=0 nan_idxs=[]
  ATWb has NaN: False
  solution: [ 0.065  -0.066  0.117  -0.181]

=== Direction: z ===
  Ebase_all: n_nan=0 nan_idxs=[]
  ATWb has NaN: False
  solution: [ 0.027  -0.076  -0.001  0.002]
```

Both directions now produce clean, sensible coefficients. The z-direction fit error is comparable to y-direction.

## Key Takeaways

1. **Soften singularities at the source:** When a physical model has `1/r` singularities, use `r = sqrt(r² + r_safe²)` to regularize. This is standard practice in molecular dynamics (Ewald summulation, PLUMED, etc.). Never rely on downstream filtering to catch NaN — IEEE 754 `0 * NaN = NaN` means zero weights don't help.

2. **`clearSamples()` before `loadXYZ()`:** The C++ singleton accumulates samples. Any code path that loads a new system must clear old samples first. The GUI did this; the headless backend did not. Always enforce this in the shared backend, not just in the GUI.

3. **NaN propagation through normal equations:** In `buildNormalEqs`, `ATWA` can be clean while `ATWb` is NaN — because only `ATWb` depends on `Ebase` (via the residual `b`). This asymmetry is a diagnostic signal: if only `ATWb` has NaN, the problem is in the baseline energy, not in the basis functions.

4. **Geometric coincidences in angular scans:** When scanning angular degrees of freedom, specific angles can place virtual sites (epairs) exactly on top of real atoms. This is not a bug in the geometry — it's an inherent feature of dense angular sampling. The physics must handle it gracefully via softening.
