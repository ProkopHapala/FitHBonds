# Debug Experience & Strategy: C++/Python Interface, Memory Initialization

Lessons distilled from real debugging sessions in the FitHBonds project (C++ library + Python GUI via ctypes).

---

## 1. Uninitialized Memory in C++ → Non-Deterministic Bugs

### The Trap
- `realloc()`, `malloc()`, and VLAs (`double arr[n]`) do **not** zero-initialize memory.
- Stack-allocated arrays (`alignas(32) double Qs[n]`) contain whatever was on the stack before — random garbage.
- If a code path doesn't explicitly write to every element, some elements retain garbage.
- This produces **non-deterministic** results: same input, different output each run, because the allocator returns different memory blocks.

### Symptoms
- Values like `1e+263`, `-5e+263`, `NaN`, or `inf` in numerical results.
- Results change between runs with identical inputs.
- Bug appears ~40% of the time (not every run) — classic uninitialized memory signature.
- Bug may disappear under ASan/Valgrind (they zero-fill or poison allocations).

### Debugging Strategy
1. **Run the same command 5-10 times in a loop** — if results vary, it's almost certainly uninitialized memory.
2. **Compare standalone vs integrated execution** — if a standalone C++ test works but the Python-wrapped version doesn't, the difference is often in memory layout/timing.
3. **Trace data flow backward from the garbage value:**
   - Find which array element holds the garbage.
   - Find where that element is written (or not written).
   - Check all allocation paths — `new`, `realloc`, `_alloc`, `_realloc`, VLAs.
4. **Add zero-initialization at allocation sites:**
   - `_realloc` → follow with `memset(arr, 0, n * sizeof(T))` or use `_alloc0`/`calloc`.
   - VLAs → cannot be zeroed easily; prefer `std::vector` or explicit loop.
5. **Check "copy only partial" patterns:**
   - `for(i=0; i<n_old; i++) dest[i] = src[i];` — what about `i >= n_old`?
   - Common when objects grow (atoms added, epairs inserted) but only original elements are copied.

### Prevention
- Always initialize arrays after allocation, especially when the size can grow.
- Use `calloc`/`memset(0)` instead of bare `malloc`/`realloc` for arrays that may not be fully written.
- In builder patterns: after `buildX()` creates a new object, verify **all** fields are set, not just the ones that existed before the build.

---

## 2. Python ↔ C++ Interface (ctypes) Pitfalls

### Buffer Lifetime & Ownership
- Python `numpy` arrays passed to C++ via `ctypes` must stay alive for the duration of the C++ call.
- If C++ stores a pointer to a Python-owned buffer, the pointer dangles after the Python object is garbage-collected.
- `np.zeros(n)` is zero-initialized — good for output buffers, but C++ must still write all elements.

### Global State in C++ Singletons
- Many C++ libraries use a global/singleton object (`W` in FitREQ_lib.cpp).
- `setup()`, `loadTypes()`, `loadXYZ()` mutate this global — calling them twice can cause double-free crashes.
- Workaround in GUI: restart the entire process (`subprocess.Popen`) instead of re-initializing.

### Parameter Flow Debugging
- Trace the full chain: Python spinbox → `setGlobalParams()` → C++ member variable → `fillTempArrays()` → `evalSample()`.
- A parameter may have no effect if:
  - The wrong `imodel` is selected (e.g. `kMorse` only used by `imodel=2`, not `imodel=1`).
  - A downstream computation zeroes it out (e.g. `E0 = 0` makes `Lepairs` irrelevant).
  - The C++ function signature doesn't match the ctypes declaration (silent wrong values).

### Debugging Strategy
- **Print at the C++ boundary**: log parameters entering and exiting `setup()`, `setGlobalParams()`, `getEs()`.
- **Test parameters in isolation**: call C++ directly from a Python script (no GUI) to verify each parameter has an effect.
- **Check ctypes `argtypes`/`restype`** match the actual C++ function signature — mismatches cause silent corruption.

---

## 3. GUI Plotting: Color Scales, Shifts, and Transpose Confusion

### Grid Orientation
- Always verify which axis is which: `G[row, col]` — is row=angle or row=distance?
- `shift_grid(G)` using `G[-1, :]` (last row) vs `G[:, -1]` (last column) gives completely different shift references.
- Document the convention clearly in comments and variable names (`G[angle, distance]`).

### pyqtgraph `axisOrder` — THE #1 Source of Transpose Bugs
- **pyqtgraph `ImageItem.setImage()` defaults to `axisOrder='col-major'`** — it treats the first array axis as **columns** (x), not rows (y).
- This means `G[y, x]` (standard NumPy row-major) is silently displayed as if it were `G[x, y]` — the image is transposed without any warning.
- **ALWAYS pass `axisOrder='row-major'` explicitly** when your array is in standard NumPy order `G[row=y, col=x]`:
  ```python
  img.setImage(G, levels=[vmin, vmax], axisOrder='row-major')
  ```
- **Do NOT try to fix transpose bugs by:** flipping data (`np.flipud`), swapping labels, using negative `setRect` heights, or transposing the array (`.T`). These are workarounds that fight the library default and lead to hours of confusion.
- **Do NOT assume `setRect` fixes orientation** — `setRect` maps pixel coordinates to plot coordinates but does NOT change how array axes map to image axes.
- **Check `axisOrder` FIRST** before any other debugging when an image looks transposed or has wrong aspect ratio. This single keyword would have saved hours of debugging.

### Shared Color Scale Pitfalls
- If reference and model are shifted independently, they become incomparable.
- Always shift both by the **same amount** (use the reference's shift for both).
- Color scale `vmin/vmax` should be derived from the reference (or global min), not independently per plot.

### "It looks wrong" → Quantify First
- Before guessing, add `print(f"min={np.nanmin(G):.3f} max={np.nanmax(G):.3f}")` before each `setImage()` call.
- This immediately reveals whether the data is wrong or just the color scale is wrong.
- Run headless (`--show 0`) to get prints without GUI interaction.

---

## 4. General Debugging Workflow

### Step 1: Reproduce Reliably
- Run the failing command 5-10 times. Note if results vary (non-determinism = memory issue).
- Minimize the reproduction: strip GUI, run headless, reduce to a script.

### Step 2: Isolate the Layer
- Is the bug in C++ (wrong energy values) or Python (wrong plotting/shift)?
- Test C++ directly from Python without GUI: same values? → C++ is fine, bug is in Python plotting.
- Different values? → Bug is in C++ computation or parameter passing.

### Step 3: Trace Data Flow
- Follow the data: Python parameter → ctypes call → C++ global → C++ computation → C++ output array → Python numpy → plot.
- Print at each boundary. The point where values go wrong narrows the search.

### Step 4: Check Assumptions
- "This parameter should affect the result" → verify by changing it and checking output.
- "This array is fully initialized" → verify by printing all elements.
- "Both code paths do the same thing" → verify by comparing outputs side by side.

### Step 5: Fix Root Cause, Not Symptoms
- Don't add `if (abs(E) > 1e10) E = 0` to hide garbage — find why the garbage exists.
- Don't shift the model independently to make it "look right" — understand why the shift is needed.
- Don't add special cases for specific runs — fix the non-determinism at its source.

---

## 5. Key Red Flags

| Symptom | Likely Cause |
|---------|-------------|
| Non-deterministic results, same input | Uninitialized memory (malloc/realloc/VLA) |
| Values like 1e+260 | Uninitialized doubles read as large numbers |
| Bug ~30-50% of runs | Uninitialized memory + allocator variance |
| Parameter change has no effect | Wrong imodel, zeroed-out downstream, ctypes mismatch |
| One plot "crap", another "fine" | Independent shift/color scale, not data corruption |
| Works standalone, fails in GUI | Memory layout difference, timing, global state |
| Works after restart, not on first load | Global singleton can't be re-initialized; or first-run memory differs |

---

## 6. Fitting–Evaluation Consistency (The "Fit Makes It Worse" Bug)

### The Trap
A linear least squares fit is mathematically correct (minimizes its own objective), but applying the solution makes the **model** error worse. This happens when the fit's objective function differs from the model's energy decomposition.

### Three Distinct Bugs Found in One Session

1. **Dual basis implementations**: Fitting used `Basis_EpairPolyExp` structs starting at power 1; model used `getEpairSR()` starting at power 2. The fit optimized `Σ c_p · f^(p+1)` but the model evaluated `Σ c_p · f^(p+2)`. Same coefficients, different functions.

2. **Epair–epair pairs in model but not in fit**: The model's `if(bEpi)` branch caught epair–epair pairs (both atoms are epairs) and computed `getEpairSR` for them. But `evalSampleCorrectionPhi` skipped epair–epair pairs. So `Emodel` included energy terms that `Ebase + phi^T x` didn't, breaking the identity `Emodel = Ebase + phi^T x`.

3. **Per-pair columns vs per-type parameters**: The fit had 32 unknowns (one set per epair–atom type pair), but the model only had 4 parameters (one set per epair type). The GUI averaged 8 per-pair coefficients into 1 per-type coefficient — a lossy projection that destroyed the optimization's optimality.

### Diagnostic Strategy: The Consistency Check

The key diagnostic tool is **`verify_consistency.py`**: check that `Emodel = Ebase + phi^T x` holds to machine precision when coefficients are non-zero.

```
Emodel[i]     = full model energy (from getEs)
Ebase[i]      = evalSampleBaseAtoms (baseline without epair corrections)
phi^T x[i]    = evalSampleCorrectionPhi · coefficient vector
diff[i]       = Emodel[i] - (Ebase[i] + phi^T x[i])
max|diff|     = should be ~1e-15 (machine precision)
```

If `max|diff|` is significantly larger than machine epsilon, there is a **structural inconsistency** between the fitting objective and the model evaluation. No amount of weight tuning or coefficient clipping will fix it — you must find and fix the structural mismatch.

### Generalization: The "Objective–Evaluation Identity"

For any linear correction model `E_model = E_base + Σ_p c_p · φ_p`, the fitting objective `min Σ w_i · (E_ref[i] - E_base[i] - Σ_p c_p · φ_p[i])²` is only correct if:

1. **Same basis functions**: The `φ_p` used in fitting are identical to those used in model evaluation. → Single source of truth (one function, not two).
2. **Same pair set**: The pairs included in `E_base` and `φ_p` are exactly the pairs included in `E_model` (minus the correction). → No extra or missing pairs.
3. **Same parameter mapping**: The coefficients `c_p` in the fit correspond 1:1 to the parameters in the model. → No averaging, no projection, no lossy reduction.

Violating any of these three conditions causes the fit to optimize a different objective than the one being evaluated.

### Debugging Workflow for "Fit Makes It Worse"

1. **Run `verify_consistency.py`** — if `max|diff| > 1e-10`, there's a structural bug. Stop debugging weights and fix the structure first.
2. **Check for dual implementations** — grep for the same mathematical function in two places. Compare outputs at identical inputs.
3. **Check pair inclusion logic** — trace which pairs are included in `E_base`, `phi`, and `E_model`. They must be consistent.
4. **Check parameter count** — `npar` in the fit must equal the number of free parameters in the model. If `npar` is larger, you're fitting more than the model can represent (averaging is a hack, not a fix).
5. **Only after consistency holds** — then debug weights, regularization, coefficient clipping, etc.

---

## 7. Red Flags (Updated)

| Symptom | Likely Cause |
|---------|-------------|
| Non-deterministic results, same input | Uninitialized memory (malloc/realloc/VLA) |
| Values like 1e+260 | Uninitialized doubles read as large numbers |
| Bug ~30-50% of runs | Uninitialized memory + allocator variance |
| Parameter change has no effect | Wrong imodel, zeroed-out downstream, ctypes mismatch |
| One plot "crap", another "fine" | Independent shift/color scale, not data corruption |
| Works standalone, fails in GUI | Memory layout difference, timing, global state |
| Works after restart, not on first load | Global singleton can't be re-initialized; or first-run memory differs |
| **Fit makes weighted error worse** | **Fitting objective ≠ model evaluation (dual basis, extra pairs, or per-pair vs per-type mismatch)** |
| **`max\|diff\|` > 1e-10 in consistency check** | **Structural inconsistency between fit and model — fix before tuning weights** |
| **R² high but model error increases** | **Fit is correct for its own objective, but objective doesn't match model** |
| **npar in fit > N free params in model** | **Per-pair columns instead of per-type; averaging is lossy** |

---

## 8. NaN from Coulomb Singularity (The "Z-Direction Nonsense" Bug)

### The Trap
Angular scans of molecular systems can produce geometric configurations where a virtual site (epair) lands exactly on a real atom — `r = 0`. The Coulomb energy `COULOMB_CONST / r` then produces `inf` or `NaN`, which propagates through the entire fitting pipeline silently.

### Why It's Hard to Detect
1. **Direction-dependent:** Only specific angular slices (e.g. z but not y) trigger the overlap. The fit works for most directions, making it seem like a "z-direction bug" rather than a physics singularity.
2. **Asymmetric NaN in normal equations:** `ATWA` (left-hand side) is clean because basis vectors `phi` don't involve `1/r`. Only `ATWb` (right-hand side) is NaN because it depends on `Ebase` via the residual `b = Eref - Ebase`. This asymmetry is a key diagnostic signal.
3. **Zero weights don't help:** In IEEE 754, `0 * NaN = NaN`. Samples with `w = 0` still contaminate the accumulation because `w * phi * NaN = NaN`. The NaN must be prevented at the source.
4. **GUI vs headless discrepancy:** The GUI calls `clearSamples()` before loading a new system; headless scripts may not. Stale samples from a previous direction can mask or expose the issue depending on load order.

### Diagnostic Strategy
1. **Check `Ebase` for all samples:** `Ebase_all = [fit.evalSampleBaseAtoms(i) for i in range(nbatch)]` — find which samples produce NaN.
2. **Check geometric overlaps:** For NaN samples, retrieve atom positions via `getSampleLayout()` and compute epair positions as `pos[host] + dir * Lepairs`. Check if any epair position coincides with a real atom position.
3. **Check `ATWb` vs `ATWA` separately:** If only `ATWb` has NaN, the problem is in the baseline energy (`Ebase`), not in the basis functions.
4. **Run one direction in isolation:** Load only the problematic direction to rule out cross-direction contamination from stale samples.

### Fix: Distance Softening
```cpp
// Before (produces NaN at r=0):
const double r = dij.norm();
const double ir = 1/r;

// After (finite at r=0):
const double r = sqrt(dij.norm2() + r_safe*r_safe);
const double ir = 1/r;
```
`r_safe` (default 0.1 Å) regularizes the singularity. At `r = 0`, the effective distance is `r_safe`, giving a large but finite Coulomb energy. This is standard practice in MD codes (Ewald, PLUMED, etc.).

### Generalization: IEEE 754 NaN Propagation
In any weighted accumulation `Σ w_i * f(x_i)`, if any `f(x_i)` is `NaN`, the sum is `NaN` regardless of the weights — even if `w_i = 0` for that term. This means:
- Filtering by weight **after** the NaN is produced is useless.
- The NaN must be prevented **before** it enters the accumulation.
- This applies to any physical model with singularities (`1/r`, `1/r²`, `log(r)`, etc.) — soften at the source.

### Fix: clearSamples() in Backend
The C++ singleton accumulates samples via `loadXYZ()`. Any code that loads a new system must call `clearSamples()` first. This must be enforced in the shared backend, not just in the GUI:

```python
def _load_system(self, xyz_path):
    self.fit.clearSamples()          # mandatory before loadXYZ
    self.fit.loadDOFSelection(...)
    self.fit.loadXYZ(xyz_path, ...)
```

---

## 9. Red Flags (Final)

| Symptom | Likely Cause |
|---------|-------------|
| Non-deterministic results, same input | Uninitialized memory (malloc/realloc/VLA) |
| Values like 1e+260 | Uninitialized doubles read as large numbers |
| Bug ~30-50% of runs | Uninitialized memory + allocator variance |
| Parameter change has no effect | Wrong imodel, zeroed-out downstream, ctypes mismatch |
| One plot "crap", another "fine" | Independent shift/color scale, not data corruption |
| Works standalone, fails in GUI | Memory layout difference, timing, global state |
| Works after restart, not on first load | Global singleton can't be re-initialized; or first-run memory differs |
| Fit makes weighted error worse | Fitting objective ≠ model evaluation (dual basis, extra pairs, or per-pair vs per-type mismatch) |
| `max|diff|` > 1e-10 in consistency check | Structural inconsistency between fit and model — fix before tuning weights |
| R² high but model error increases | Fit is correct for its own objective, but objective doesn't match model |
| npar in fit > N free params in model | Per-pair columns instead of per-type; averaging is lossy |
| **ATWb has NaN but ATWA is clean** | **Coulomb `1/r` singularity at r=0 in Ebase — epair overlaps atom geometrically** |
| **Fit works for y-direction but not z** | **Geometric coincidence in z-scan places epair at atom position — soften `1/r`** |
| **Ebase is NaN for specific samples only** | **Geometric overlap (r=0) in those samples — use `r = sqrt(r² + r_safe²)`** |
| **0 * NaN = NaN in weighted sum** | **IEEE 754: zero weight does NOT prevent NaN propagation — fix at source** |
| **GUI works but headless crashes on 2nd system** | **Missing `clearSamples()` before `loadXYZ()` in headless backend** |
