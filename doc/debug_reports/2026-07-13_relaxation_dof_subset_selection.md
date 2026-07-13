# Debug Report: Linear-Fit ↔ Relaxation Parity — Weighting Consistency, State Isolation, and DOF Subset Selection

**Date:** 2026-07-13
**Files modified:**
- `cpp/molecular/FitREQ.h` — `getTypeFromDOFs()` fixed to copy DOFs into output correctly
- `tests/tFitREQ/fitreq_backend.py` — `parse_relax_selection()` parser, `parse_dof_file()`, `write_dof_file()`
- `tests/tFitREQ/gui_fitreq_pg.py` — relaxation DOF selector UI, `_make_relax_dof_file()`, `run_relax()`, `edit_relax_dof_file()`, weighted-error display, CLI `--relax-dof-file`
- `tests/tFitREQ/dofSelection_H2O_MorseSR_relax.dat` — new relaxation DOF template file

## Problem Summary

The FitHBonds GUI supports two complementary optimization paths for fitting H-bond interaction parameters:

1. **Linear epair fit** — closed-form least squares for epair short-range correction coefficients, using streamed normal equations (`buildNormalEqs_Epair` in C++)
2. **Relaxation (iterative gradient descent)** — FIRE/Barzilai-Borwein optimizer for atom-type DOF parameters (R, E, Q, H), using per-sample weighted squared error (`evalSampleError` → `run` in C++)

These two paths must be **consistent**: they must use the same sample weights, the same model evaluation, the same filter settings, and the same parameter space. Without this consistency, results from one path cannot be compared with or feed into the other, and the user cannot iteratively refine parameters by alternating between linear fit and relaxation.

The core issues were:

1. **Parameters zeroed after relaxation** — the C++ getter `getTypeFromDOFs()` did not correctly sync DOF values back to the caller, so optimized parameters were lost when the GUI tried to read them.
2. **Weighting inconsistency** — the relaxation path and the linear fit path needed to use the same `compute_fit_weights` function with the same GUI controls (kT, clamp start, clamp max), and the same `EmodelCut` filter settings.
3. **No persistent weighted-error display** — the user could not see the weighted error sum except transiently in the "Weighted Error" panel mode, making it impossible to compare the two paths' effectiveness.
4. **No relaxation DOF subset selection** — relaxation always used the same DOF set as the linear fit, preventing the user from relaxing only specific parameters (e.g., just R and H of O_3) while keeping others fixed.
5. **Parser over-strictness** — the relaxation selector parser rejected trailing commas and extra whitespace that do not change semantic meaning.

## Root Causes

### 1. `getTypeFromDOFs` Broken — Parameters Lost After Relaxation

**Location:** `cpp/molecular/FitREQ.h:1021`

The relaxation loop in `run_relax()` calls `fit.getTypeFromDOFs(ityp)` to read optimized parameters back after `fit.run()` completes. The C++ function must:
1. Call `typeFromDOFs(i)` — syncs DOF array values into `typeREQs[i]` (only for components that have a DOF mapping; unmapped components retain their previous value)
2. Copy `typeREQs[i]` into the caller's output buffer

The Python binding (`pyBall/FitREQ.py:372`) passes a `double*` buffer that the C++ library wrapper (`cpp/libs/FitREQ_lib.cpp:280`) casts to `Quat4d&`. The function was not correctly performing step 1 before step 2, so the output buffer received stale values (zeros in many cases) instead of the optimized DOF values.

**Fix:**
```cpp
void getTypeFromDOFs(int i, Quat4d& REQ ){ typeFromDOFs(i); REQ=typeREQs[i]; }
```

This ensures `typeFromDOFs(i)` runs first, pulling current DOF array values into `typeREQs[i]`, then the result is copied to the output. Without this, the GUI spin boxes would show zeros after relaxation, effectively destroying the optimization result.

### 2. Weighting Consistency Between Linear Fit and Relaxation

**Locations:**
- `tests/tFitREQ/fitreq_backend.py:158-180` — `compute_fit_weights()`
- `tests/tFitREQ/gui_fitreq_pg.py:970-983` — linear fit weight setup (`run_fit_epairs`)
- `tests/tFitREQ/gui_fitreq_pg.py:1298-1310` — relaxation weight setup (`run_relax`)

Both paths compute weights using the same function and the same GUI controls:

```python
kT = self.spin_w_kT.value() * kcal2eV
E_clamp_start = self.spin_w_clamp_start.value() * kcal2eV
E_clamp_max = self.spin_w_clamp_max.value() * kcal2eV
E_shifted = self.session.get_shifted_energies()
weights = compute_fit_weights(E_shifted, kT=kT, E_clamp_start=E_clamp_start, E_clamp_max=E_clamp_max)
fit.setWeights(weights)
```

The weight function combines:
- **Boltzmann factor**: `exp(-E/kT)` — emphasizes the attractive well over the repulsive wall
- **Soft-clamp**: `smoothstep_down(E, E_clamp_start, E_clamp_max)` — smoothly zeros out very repulsive samples

Both paths also set the same C++ model-energy filter:
```python
fit.setFilter(EmodelCut=emodel_cut, EmodelCutStart=emodel_cut_start,
              ListOverRepulsive=-1, PrintOverRepulsive=-1, DiscardOverRepulsive=-1)
```

**Key insight:** The `EmodelCut` filter in `evalSampleError` is currently commented out in C++ (lines 1581-1586). Both paths rely entirely on the `weights` array for sample filtering — the soft-clamp in `compute_fit_weights` already zeroes over-repulsive samples. This is consistent: both paths see the same effective sample set.

**Normalization difference (by design):** The relaxation path normalizes weights by `invWsum` (`wi *= invWsum` in `evalSampleError`), while the linear fit uses raw weights in `accumNormalEqs`. This is correct — the linear solve is invariant to weight scaling (both ATWA and ATWb scale equally), while the gradient descent step size depends on the error magnitude, so normalization keeps the optimizer stable regardless of the number of samples.

### 3. Persistent Weighted-Error Display

**Location:** `tests/tFitREQ/gui_fitreq_pg.py:182-183, 603-604, 626-627`

Previously, the weighted error sum was only visible when the user selected "Weighted Error" as the third-panel mode. Now it is always visible:

- A persistent `QLabel` (`self.lbl_weighted_error`) in the controls panel shows `Σ weighted |error|: <value> kcal/mol`
- The third-panel title always includes `Σw|error|=<value>` regardless of the selected diff view mode
- The weighted error is computed on every plot update via `_weighted_error_grid()`, using the same weights as both fitting paths

This allows the user to:
- See the effect of slider changes on the weighted error in real time
- Compare the weighted error before and after linear fit
- Compare the weighted error before and after relaxation
- Verify that both optimization paths are reducing the same metric

### 4. Relaxation DOF Subset Selection

**Location:** `tests/tFitREQ/gui_fitreq_pg.py:205-210, 1265-1277, 1279-1349`

The linear fit and relaxation optimize different parameter spaces:
- **Linear fit**: epair correction coefficients (E, Q components of epair types)
- **Relaxation**: atom-type DOF parameters (R, E, Q, H of any type)

Previously, relaxation used the same DOF file as the linear fit (`dofSelection_H2O_MorseSR_linear.dat`), which was too restrictive — it only included the parameters relevant to linear fitting, not the full set the user might want to relax.

The solution separates the two concerns:
- **Linear-fit DOF file** (`dofSelection_H2O_MorseSR_linear.dat`): defines which parameters the linear solver optimizes
- **Relaxation DOF template** (`dofSelection_H2O_MorseSR_relax.dat`): contains all possible DOFs with wider bounds
- **Text selector** (GUI `QLineEdit`): user types e.g. `O_3{R,H},H_O{E,H}` to select a subset
- `_make_relax_dof_file()` filters the template by the selector → temporary file → `fit.loadDOFSelection(temp_file)` → run relaxation → `fit.loadDOFSelection(self.dof_file)` restores linear-fit mapping

**State isolation** is critical: the relaxation must not corrupt the linear-fit DOF mapping. The `run_relax()` method uses a `try/finally` block to guarantee the original DOF file is always restored, even if relaxation crashes.

### 5. Parser Permissiveness

**Location:** `tests/tFitREQ/fitreq_backend.py:261-300` — `parse_relax_selection()`

The initial parser rejected trailing commas (e.g., `O_3{R,H},`) and extra whitespace. This was overly strict — these are cosmetic variations that do not change the semantic meaning.

**Principle:** A parser should accept any input with unambiguous meaning and reject only semantic errors (unknown types, invalid component letters, duplicates, genuinely malformed input).

**Fix:** The trailing-text check strips commas and whitespace before testing for leftover content:
```python
trailing = text[end:].strip().strip(', \t\n')
if trailing:
    raise ValueError(...)
```

The inter-group separator check also strips commas and whitespace, allowing `,,` between groups and leading/trailing commas.

## What Was Fixed

| Issue | Root Cause | Fix |
|-------|-----------|-----|
| Parameters zeroed after relaxation | `getTypeFromDOFs` did not sync DOFs before copying | Call `typeFromDOFs(i)` before copying `typeREQs[i]` to output |
| Weighting inconsistency between paths | Both paths needed same weights + filter settings | Unified: same `compute_fit_weights` call, same `setFilter` call in both `run_fit_epairs` and `run_relax` |
| Weighted error not visible | Only shown in "Weighted Error" panel mode | Persistent `QLabel` + always-on `Σw|error|` in third-panel title |
| No relaxation DOF subset | Single DOF file for both paths | Separate relaxation template + text selector + temporary filtered file |
| Relaxation could corrupt linear-fit DOF mapping | No state save/restore | `try/finally` restores original DOF file after relaxation |
| Parser rejected trailing commas | Trailing-text check used `.strip()` only | Also strip commas: `.strip().strip(', \t\n')` |
| No CLI argument for relaxation DOF file | Hardcoded default path | Added `--relax-dof-file` argument |

## Generalized Lessons

### Two-Path Optimization Parity

When a system has two optimization paths (closed-form and iterative) for related but different parameter spaces:

1. **Shared weighting**: Both paths must use the same sample weighting function with the same parameters. The weight function should be defined in one place and called by both paths.
2. **Shared model evaluation**: The model energy `Emodel` must be computed identically in both paths. The consistency identity `Emodel = Ebase + φ^T x` must hold to machine precision (see previous debug report on linear fit weighted error discrepancy).
3. **Shared filter settings**: Both paths must see the same set of active samples. If one path filters out over-repulsive samples and the other doesn't, their objectives are different and results cannot be compared.
4. **Normalization awareness**: The linear solve is scale-invariant (both sides of the normal equations scale equally), but gradient descent is not. The iterative path may normalize weights; the linear path need not. This is correct but must be understood.
5. **Persistent objective display**: The user must be able to see the shared objective (weighted error) at all times, not just during optimization, to verify that both paths are improving the same metric.

### Permissive Parsing Principle

When designing text-input parsers for user-facing tools:

1. **Accept all inputs with unambiguous meaning.** Trailing commas, leading commas, extra whitespace, and empty groups (e.g., `,,`) are cosmetic — they do not change what the user is asking for.
2. **Reject only semantic errors.** Unknown type names, invalid component letters, duplicate parameters, and genuinely malformed input (missing braces, non-matching braces) are real errors.
3. **Never punish users for aesthetics.** A user typing `O_3{R,H},` should not get an error message — the comma is a natural typing habit and the meaning is crystal clear.
4. **Test both permissive acceptance and strict rejection.** Every parser should have test cases for both "should pass" and "should fail" categories, including edge cases that test the boundary between cosmetic and semantic.

### State Isolation for Multi-Phase Optimization

When an optimization workflow has multiple phases (linear fit, relaxation) that use different parameter subsets:

1. **Use separate configuration files** for each phase — never mutate the linear-fit DOF mapping in-place.
2. **Save and restore state** — load the phase-specific config, run the phase, then restore the original config in a `finally` block.
3. **Sync GUI state before and after** — read current parameter values into a snapshot before optimization, then write optimized values back to both the backend and the GUI widgets.
4. **Clean up temporary files** — use `tempfile.NamedTemporaryFile(delete=False)` and `os.unlink()` in a `finally` block.

## Verification

- **Parser tests**: 8 permissive cases (trailing/leading commas, extra spaces, double commas) all accepted; 7 strict cases (empty, missing braces, invalid components, duplicates, unknown types, trailing non-comma text) all rejected.
- **Headless GUI startup**: `QT_QPA_PLATFORM=offscreen python3 gui_fitreq_pg.py --show 0` exits with code 0.
- **C++ backend**: `getTypeFromDOFs` verified to correctly return optimized values after relaxation.
- **Weighting parity**: Both `run_fit_epairs` and `run_relax` use the same `compute_fit_weights` call with the same GUI spin box values, and the same `setFilter` call with the same `EmodelCut`/`EmodelCutStart` values.
- **Weighted error display**: `Σ weighted |error|` label is always visible in the controls panel; `Σw|error|` appears in every third-panel title mode.

## Related Debug Reports

- `2026-07-13_linear_fit_weighted_error_discrepancy.md` — Fixed the linear fit's model consistency (`Emodel = Ebase + φ^T x`), which is a prerequisite for parity with relaxation. Without this fix, the linear fit was optimizing a different objective than what the model evaluates.
- `2026-07-11_uninitialized_epair_charges_and_gui_plotting_fixes.md` — Fixed non-deterministic garbage energies and grid shifting, which affected both paths equally.
- `2026-07-13_zdirection_nan_coulomb_overlap.md` — Fixed NaN propagation from Coulomb singularities, which corrupted both the linear fit (via `ATWb`) and the relaxation (via `evalSampleError`).
