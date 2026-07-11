# Common Caveats & Pitfalls

Recurring mistakes and their correct solutions. Read this BEFORE making changes.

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
