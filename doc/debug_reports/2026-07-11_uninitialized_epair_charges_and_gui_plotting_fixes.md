# Debug Report: Uninitialized Epair Charges and GUI Plotting Fixes

**Date:** 2026-07-11  
**Files modified:**
- `cpp/molecular/FitREQ.h`
- `tests/tFitREQ/gui_fitreq_pg.py`

## Problem Summary

The PyQtGraph visualizer (`gui_fitreq_pg.py`) exhibited two main issues:

1. **Non-deterministic garbage model energies**: The model plot showed wildly incorrect values (e.g. `-5e+263`) on ~40% of runs, alternating with correct values. This happened on both startup auto-load and `--xyz` restart paths.
2. **Model plot appeared "all repulsive" on startup**: The model's attractive well was invisible due to incorrect grid shifting and color scaling.

## Root Causes

### 1. Uninitialized Electron Pair Charges (C++ — `FitREQ.h`)

**Location:** `FitREQ::addAndReorderEpairs()` at `cpp/molecular/FitREQ.h:653-657`

**Mechanism:**
- `builder.buildBondsAndEpairs()` creates a new `Atoms` object via `exportAtoms()`.
- `exportAtoms()` calls `new Atoms(n, ...)` which uses `_realloc()` to allocate the `charge` array — **without zeroing it**.
- After `buildBondsAndEpairs` returns, only original atom charges are copied:
  ```cpp
  for(int i=0; i<natbak; i++){ atoms->charge[i] = bak->charge[i]; }
  ```
- Electron pair atoms (indices `natbak..natoms-1`) retain **uninitialized garbage** from `realloc`.
- In `fillTempArrays()` (line 997), when `buseTypeQ=false`, the epair charge is read as:
  ```cpp
  Qep = atoms->charge[iE];  // garbage!
  ```
- This garbage charge propagates into Coulomb energy calculations, producing values like `-3.86e+263`.
- The non-determinism arises because `realloc` returns whatever memory the allocator provides, which varies between runs.

**Fix:** Zero-initialize epair charges after `buildBondsAndEpairs`:
```cpp
for(int i=0; i<natbak; i++){ atoms->charge[i] = bak->charge[i]; }
// Electron pair atoms (added by builder) have uninitialized charges from _realloc
// Epairs are dummy atoms — their charge is 0; H-bond interaction is controlled by
// the H parameter in typeREQs, not by Coulomb charge. Zero them to prevent garbage.
for(int i=natbak; i<atoms->natoms; i++){ atoms->charge[i] = 0.0; }
```

**Verification:** 10 consecutive `--xyz` runs all produce identical `GMS_plot: min=-0.999 max=99.285` (was: 4/10 had garbage like `-5e+263`).

### 2. `shift_grid` Using Wrong Axis (Python — `gui_fitreq_pg.py`)

**Location:** `shift_grid()` at `tests/tFitREQ/gui_fitreq_pg.py:114`

**Mechanism:**
- Grid is `G[angle, distance]`.
- `shift_grid` was using `G[-1, :]` (last **angle** row) as the zero-reference.
- Should use `G[:, -1]` (last **distance** column, r=20Å) where interaction is ~0.
- Using the wrong row gave an incorrect shift reference, distorting the energy zero point.

**Fix:**
```python
# Before (wrong):
last = G[-1, :] if G.ndim == 2 and G.shape[0] > 0 else np.array([0.0])
# After (correct):
last = G[:, -1] if G.ndim == 2 and G.shape[1] > 0 else np.array([0.0])
```

### 3. Model and Reference Shifted Independently (Python — `gui_fitreq_pg.py`)

**Location:** `do_evaluate_and_plot()` at `tests/tFitREQ/gui_fitreq_pg.py:505`

**Mechanism:**
- Reference was shifted via `shift_grid(Gref)` (subtracting ref's far-distance min).
- Model was shifted via `shift_grid(Gm)` independently (subtracting model's far-distance min).
- The model's far-distance min is ~0 (no interaction at r=20Å), so the model was not shifted at all.
- The model's attractive well (-4 kcal/mol) was at positive values after shifting, invisible within the reference-based color scale (-5.4 to +5.4).

**Fix:** Shift both by the same `ref_shift` from the reference:
```python
GRS_shifted, ref_shift = shift_grid(self.session.Gref)
Gm_clean = Gm.copy()
Gm_clean[np.abs(Gm_clean) > 1e10] = np.nan
GMS = (Gm_clean - ref_shift) if Gm is not None else None
```

### 4. `kMorse`/`Lepairs` Parameter Changes Have No Effect (Known Limitation)

**Finding:** With `imodel=1` (Lennard-Jones model, `evalExampleDerivs_LJQH2`):
- `kMorse` is only used by `imodel=2` (Morse model) — has **no effect** with `imodel=1`.
- `Lepairs` changes epair positions in `fillTempArrays`, but with epair `EvdW=0` (type `E`: `REQH={0.3, 0.0, -0.5, 0.0}`), the LJ energy for epair pairs is `E0 = 0 * something = 0`, so epair position doesn't matter.
- The H-bond correction (`H = REQi.w * REQj.w`) modifies the LJ well depth, but requires `E0 > 0` to have any effect.

**Status:** This is a parameter/model issue, not a code bug. The epair type needs nonzero `EvdW` for H-bond interactions to work through the LJ+H formula.

## Other Changes

- Removed dead `chk_kcal` checkbox from GUI controls (was not connected to anything).
- Changed auto-load timer from 100ms to 0ms for immediate startup loading.
- Added NaN clipping (`>1e10 → NaN`) to model grid before plotting (safety measure).

## Verification

- Both auto-load and `--xyz` paths produce identical, deterministic results.
- Model min (-4.1 kcal/mol) is now visible within the color scale (-5.4 to +5.4).
- Reference min (-4.5 kcal/mol) is close to model min, showing the model captures the attractive well.
