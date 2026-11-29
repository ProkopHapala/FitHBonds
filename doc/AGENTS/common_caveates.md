# Common Caveats & Pitfalls

Recurring mistakes and their correct solutions. Read this BEFORE making changes.

**For ANY plotting work, read `doc/AGENTS/plotting_conventions.md` FIRST** — canonical plotting functions, scan data format caveats (two-plane structure), and the repo-wide `*.png` gitignore trap are documented there.

---

## 0. pyqtgraph General Peculiarities (READ FIRST)

pyqtgraph is a fast plotting library but has several non-obvious behaviors that repeatedly cause bugs. These are the key things to always keep in mind:

### setRect maps pixel coordinates to plot coordinates — independently per axis
`img.setRect(x, y, w, h)` maps the image's pixel grid `[0, W] × [0, H]` to plot coordinates `[x, x+w] × [y, y+h]`. Each axis can use **different units** — they are independent. This is critical for polar plots where x=pixels and y=degrees.

### axisOrder determines which array axis goes where
- `axisOrder='col-major'` (DEFAULT): first array axis → x (columns), second → y (rows). This is **transposed** from standard NumPy `G[row, col]`.
- `axisOrder='row-major'`: first array axis → y (rows), second → x (columns). This matches standard NumPy.
- **Always use `'row-major'`** for `G[y, x]` arrays. Never try to fix transposition with `.T`, `flipud`, or label swapping.

### Auto-range fits ALL items, not just the image
When you add `InfiniteLine`, `PlotCurveItem`, `ScatterPlotItem`, or any other plot item, pyqtgraph's auto-range includes them in the view bounds. If a scan line extends beyond the image, the view zooms out to show it, making the image tiny.
- **Fix**: Call `p.disableAutoRange()` before adding items, then explicitly `p.setXRange()` / `p.setYRange()` to the image bounds afterward.

### setAspectLocked ties x and y scaling together
`setAspectLocked(True)` forces equal data-to-pixel ratio on both axes. This is correct only when both axes use the **same units** (e.g. cartesian: Å vs Å). For polar plots (degrees vs pixels, or degrees vs Å), this squeezes the image.
- **Cartesian**: `setAspectLocked(True, ratio=1.0)`
- **Polar**: `setAspectLocked(False)` — always.

### ViewRange vs setRect
`setRect` changes the coordinate mapping of the image, but does NOT change the plot's view range. The view range is controlled separately by `setXRange`/`setYRange` or auto-range. If the image looks wrong after `setRect`, check whether auto-range or a previous `setXRange` is overriding the view.

### Labels must match the actual coordinate mapping
If `axisOrder='row-major'` maps axis 0 (angle) → y and axis 1 (distance) → x, then `setLabel('bottom', ...)` must describe the x-axis (distance) and `setLabel('left', ...)` must describe the y-axis (angle). Getting this backwards is one of the most common mistakes.

### Key takeaway
pyqtgraph separates three concerns that are easily confused:
1. **Array → image mapping** (controlled by `axisOrder`)
2. **Image pixel → plot coordinate mapping** (controlled by `setRect`)
3. **Plot coordinate → screen viewport** (controlled by `setXRange`/`setYRange`/auto-range)

Each must be set correctly and consistently. A bug in any one produces transposed, squeezed, or mislabeled plots.

---

## 1. pyqtgraph Image Axis Order (THE BIGGEST TIME SINK)

### Problem
pyqtgraph `ImageItem.setImage()` defaults to `axisOrder='col-major'` — it treats the **first** array axis as columns (x), not rows (y). Standard NumPy arrays `G[row, col]` = `G[y, x]` are silently transposed.

### Symptom
- Image looks transposed or rotated 90°
- Aspect ratio is wrong (circle looks like ellipse)
- Axis labels don't match data

### Correct Fix
```python
img.setImage(G, levels=[vmin, vmax], axisOrder='row-major')
```

### WRONG Fixes (do NOT do these)
- `np.flipud()` / `np.fliplr()` — fights the default, doesn't fix root cause
- Swapping x/y labels — hides the problem, doesn't fix data mapping
- Negative `setRect` height — introduces new bugs
- Array `.T` transpose — may work but obscures intent; use `axisOrder` instead

### Rule
**Always pass `axisOrder='row-major'` when your array is standard NumPy `G[y, x]`.** Check this FIRST before any other axis/transpose debugging.

---

## 2. Polar to Cartesian Coordinate Mapping

### Convention
- `x = r * cos(angle)` — along scan/approach axis
- `y = r * sin(angle)` — perpendicular to scan axis
- Domain: x ∈ [0, 6] (approach direction), y ∈ [-4, 4] (symmetric)
- Grid step: `dx = 0.1 Å` for both axes

### Common Mistake
Using `x = r*sin(angle), y = r*cos(angle)` rotates the map 90°, putting the scan axis along y instead of x.

---

## 3. Grid Sorting (Shared Central Point in Angular Scans)

### Problem
Two perpendicular angular scans share one central point. The central point appears only once (as first frame), making angle sorting non-trivial.

### Solution
```python
order = np.argsort(A)
V = V[order, :]
A = A[order]
# Build seq in ORIGINAL frame order, mapping to sorted positions:
inv_order = np.empty_like(order)
inv_order[order] = np.arange(len(order))
seq = []
for iy_old, (s, e) in enumerate(rows):
    iy_new = inv_order[iy_old]
    for ix in range(e - s):
        seq.append((iy_new, ix))
```

### Key Insight
`seq` must map **original frame index** → **sorted grid position**. Model energies from `getEs()` come in original frame order. If you build `seq` in sorted order, model energies land in wrong grid cells.

---

## 4. C++ Global State & Re-initialization

### Problem
C++ libraries with global singletons (e.g. `W` in FitREQ_lib.cpp) cannot be safely re-initialized:
- `loadTypes()` called twice → "ElementType is duplicated" crash
- `loadXYZ()` called twice → samples appended, not replaced

### Solution
- One-time init (`setup`, `loadTypes`) runs only once per process (guard with `_initialized` flag)
- For system switching: call `clearSamples()` to free old samples, then `loadXYZ()` with new file
- Never call `loadTypes()` twice in the same process

---

## 5. Uninitialized Memory in C++ (realloc/VLA)

### Problem
`realloc()`, `malloc()`, and VLAs do NOT zero-initialize. After `buildBondsAndEpairs()` adds atoms, new atom fields (e.g. `charge`) contain garbage.

### Symptom
Non-deterministic results: same input, different output each run. Values like `1e+263`.

### Solution
Explicitly zero new elements after any allocation that grows:
```cpp
for(int i=natbak; i<atoms->natoms; i++){ atoms->charge[i] = 0.0; }
```

---

## 6. Energy Grid Normalization (shift_grid)

### Convention
- `G[angle, distance]` — row=angle, col=distance
- Reference for shift: **last column** `G[:, -1]` (largest distance r=20Å, near-zero interaction)
- NOT last row `G[-1, :]` (last angle — wrong reference)

### Rule
Both reference and model must be shifted by the **same amount** (reference's shift). Never shift independently.

---

## 7. Dual Basis Function Implementations (THE FITTING BUG)

### Problem
When the same mathematical function (e.g. polynomial basis for epair corrections) is implemented in **two separate places** — one for fitting, one for model evaluation — they can silently drift apart. This happened with:
- `Basis_EpairPolyExp/PolyGauss` structs (used by fitting)
- `getEpairSR()` (used by model evaluation)

The structs started at power 1 (`fp=f`) while `getEpairSR` started at power 2 (`fp=f*f`). The fit optimized different basis functions than the model used, so applying the fitted coefficients **increased** the error instead of decreasing it.

### Symptom
- Linear least squares fit produces coefficients that make the weighted error **worse**
- R² is high (fit is mathematically correct for its own objective), but the model error increases
- The fit "works" mathematically but is optimizing the wrong function

### Solution
**Single source of truth.** Eliminate redundant basis implementations. Use `getEpairSR()` everywhere — both in `evalSampleCorrectionPhi()` (fitting) and `evalExampleDerivs_*_SR()` (model evaluation). Call it with zero coefficients to extract basis values: `getEpairSR(r, zero_coefs, 0.0, dEdcoef)` fills `dEdcoef[p] = φ_p(r)`.

### Rule
**Never duplicate a mathematical function across fitting and evaluation paths.** If you must, add a parity test that compares outputs at identical inputs.

---

## 8. Per-Pair vs Per-Type Fitting Columns

### Problem
The model uses **per-type** coefficients: one set of npow coefficients per epair type (e.g. E, E_h). But the fitting system was building **per-pair** columns: one set per (epairType, atomType) pair, producing 8× more unknowns than the model has parameters. The GUI then **averaged** per-pair coefficients down to per-type — a lossy operation that destroyed the optimization's correctness.

### Symptom
- Fit solves a 32×32 system but model only has 4 parameters
- Averaging 8 per-pair coefficients into 1 per-type coefficient gives a suboptimal result
- Weighted error may increase after fit even when the linear system is correctly solved

### Solution
`buildPairFits()` assigns columns **per epair type** (not per pair). `evalSampleCorrectionPhi()` **accumulates** basis values from all atom types into the same epair-type column. The fit directly solves for the per-type coefficients the model uses. No averaging needed.

### Rule
**The number of unknowns in the linear system must exactly match the number of free parameters in the model.** If the model has N parameters, the normal equations must be N×N. Any mismatch (more unknowns → averaging, fewer → can't represent all parameters) is a bug.

---

## 9. Epair–Epair Interactions

### Problem
Epair–epair pairs (both atoms are electron pairs) were inadvertently included in the model energy via `if(bEpi)` catching the case where both i and j are epairs. But `evalSampleCorrectionPhi` skips epair–epair pairs (`if(bEpi==bEpj) continue`). This caused `Emodel ≠ Ebase + phi^T x`.

### Symptom
- Consistency check (`verify_consistency.py`) shows `max|diff| ~ 0.15 eV` instead of `~1e-15`
- Fit appears to work but the model energy includes terms the fit doesn't account for

### Solution
In all `_SR` functions, use `if(bEpi && !bEpj)` instead of `if(bEpi)`. Epairs interact only with real atoms, never with each other. This must be consistent across:
- `evalExampleDerivs_*_SR()` — model energy
- `evalSampleBaseAtoms()` — baseline energy
- `evalSampleCorrectionPhi()` — basis vector

### Rule
**Epair–epair pairs are always skipped.** Epairs model the interaction between a lone pair and a real atom. Epair–epair interactions have no physical meaning in this model and introduce inconsistency between fitting and evaluation.

---

## 10. Coulomb Singularity at r=0 (Epair–Atom Overlap)

### Problem
In angular scans, specific geometric configurations can place an epair virtual site exactly on top of a real atom (`r = 0`). The Coulomb energy `E = Q_i * Q_j * COULOMB_CONST / r` then computes `1/0 = inf` or `NaN`, which propagates through the entire fitting pipeline.

### Symptom
- `ATWb` vector in normal equations contains `NaN` while `ATWA` matrix is clean
- Linear solve returns garbage coefficients (all ~10, huge error)
- Only specific angular slices (e.g. z-direction) are affected — others work fine
- `Ebase` is `NaN` for specific samples (geometric overlap), not all samples

### Why Zero Weights Don't Help
In IEEE 754, `0 * NaN = NaN`. Even if a sample has weight `w = 0` (due to high energy), the accumulation `w * phi[p] * b` in `buildNormalEqs` produces `NaN` because `b = Eref - Ebase` is `NaN`. The NaN must be prevented at the source, not filtered downstream.

### Solution
Soften the distance calculation:
```cpp
const double r = sqrt(dij.norm2() + r_safe*r_safe);
```
where `r_safe` is a small constant (default 0.1 Å). At `r = 0`, the effective distance becomes `r_safe`, giving a finite (large but bounded) Coulomb energy. This is standard practice in molecular dynamics codes.

### Rule
**Always soften `1/r` singularities.** Never use bare `r = dij.norm()` followed by `1/r` — use `r = sqrt(dij.norm2() + r_safe²)`. This applies to all Coulomb sites: `evalSampleBaseAtoms`, `evalExampleDerivs_*_SR`, and any function computing `COULOMB_CONST / r`.

---

## 11. clearSamples() Before loadXYZ()

### Problem
`loadXYZ()` appends samples to the C++ global singleton — it does not clear existing samples. Loading a second system without clearing first accumulates samples from both systems, causing stale data to contaminate the fit.

### Symptom
- Crashes when loading a second system (e.g., z-direction after y-direction)
- Stale samples from previous system produce unexpected NaN or wrong results
- GUI works (it calls `clearSamples()`) but headless scripts don't

### Solution
Always call `fit.clearSamples()` before `fit.loadXYZ()`:
```python
def _load_system(self, xyz_path):
    self.fit.clearSamples()          # clear old samples first
    self.fit.loadDOFSelection(...)   # reload DOF selection
    self.fit.loadXYZ(xyz_path, ...)  # load new system
```

### Rule
**`clearSamples()` is mandatory before `loadXYZ()`.** This must be enforced in the shared backend (`fitreq_backend.py`), not just in the GUI. The C++ `loadXYZ()` function does not auto-clear — this is by design (allows incremental loading for advanced use cases).

---

## 12. Polar Plot Mixed-Unit Axes & Viewport Fitting

### Problem
Polar energy grids `G[angle, distance]` have axes in **different units** (degrees vs Å or pixels). This causes two recurring mistakes:

1. **Squeezed image**: Using `setRect` with actual distance values (1.5–20 Å) on x and angle values (0–180°) on y makes the image extremely squeezed because pyqtgraph tries to fit both ranges into the viewport, and the distance range is tiny compared to the angle range.

2. **Auto-range overriding viewport**: After adding scan line items (InfiniteLine, PlotCurveItem, ScatterPlotItem) to the plot, pyqtgraph auto-ranges to fit **all items**, not just the image. This zooms out to include scan lines that extend beyond the image, making the image tiny.

### Solution
- **Use `setRect` with mixed units**: x in pixel indices `[0, n_dist]`, y in degrees `[ang[0], ang[-1]]`:
  ```python
  img.setRect(0, ang[0], n_dist, ang[-1] - ang[0])
  ```
- **No equal aspect** in polar (`setAspectLocked(False)`) — degrees and pixels are not commensurate. Only cartesian plots use `setAspectLocked(True, ratio=1.0)` since both axes are in Å.
- **Disable auto-range and force viewport** after adding all overlay items:
  ```python
  p.disableAutoRange()
  # ... add scan lines ...
  p.setXRange(0, n_dist, padding=0)
  p.setYRange(ang_lo, ang_hi, padding=0)
  ```

### Rule
**Polar plots use mixed units (pixels for distance, degrees for angle). Never use `setAspectLocked(True)` for polar. Always `disableAutoRange()` before adding overlay items, then explicitly `setXRange`/`setYRange` to image bounds afterward.**

---

## 13. Stacked 1D Plots: Common rmin from Reference

### Problem
When showing energy decomposition (`E_base + E_corr = E_model`) as a function of angle, calling `extract_min_curves` independently for each grid (`Gbase`, `Gcorr`, `GMS`) finds the minimum energy at **different distance columns** per angle. Since `Gcorr = Gm - Gbase` only holds element-wise at the same grid cell, sampling at different columns breaks the identity:

```
eBase[ia] = min_r Gbase[ia, r]  → at r_base(ia)
eCorr[ia] = min_r Gcorr[ia, r]  → at r_corr(ia)  ≠ r_base(ia)
eModel[ia] = min_r GMS[ia, r]   → at r_model(ia)  ≠ r_base(ia)

eBase[ia] + eCorr[ia] ≠ eModel[ia]  ← broken!
```

### Symptom
- Radial plot (fixed angle, all distances) looks correct: `d_base + d_corr = d_model` holds element-wise.
- Angular plot (at rmin) shows `E_base + E_corr` below `E_model`, even though `E_model` matches `E_ref` at the minimum.

### Solution
Find the rmin column index **once** from the reference grid, then sample all components at that same column:

```python
# Find column index of min energy per angle from reference
ir_min = np.nanargmin(np.where(np.isfinite(GRS), GRS, np.inf), axis=1)
# Sample all grids at the same column
eBase[ia] = Gbase[ia, ir_min[ia]]
eCorr[ia] = Gcorr[ia, ir_min[ia]]
eModel[ia] = GMS[ia, ir_min[ia]]
# Now eBase + eCorr = eModel by construction
```

### Rule
**Always use the same distance column (from reference rmin) for all components in angular profiles.** Never call `extract_min_curves` independently per grid — it finds different minima and breaks the decomposition identity.
