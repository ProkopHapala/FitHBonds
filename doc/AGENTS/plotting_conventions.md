# Canonical Plotting Conventions (READ BEFORE ANY PLOT WORK)

**HARD RULE: Never write ad-hoc plotting code for fit results. The canonical plotting functions already exist and are listed here. Use them verbatim. If they cannot express what you need, extend THEM — do not reimplement.**

## Where the canonical plotting lives

The canonical plotting functions are in the **library**, not in test scripts:

**`pyBall/FitREQ.py`** (module `fit`):
- `fit.plotEWs(Erefs, Emodel, weights, weights0, Emin, EminFac=1.2, bKcal=True)` — THE canonical 1D fit-quality plot: per-sample energies, black dots = E_ref, red line = E_model, green = weights. ylim symmetric `±Emin*EminFac`. Creates its own figure `figsize=(15,5)`. Caller adds title + savefig.
- `fit.plot_Epanels_diff(Emodels, Erefs, ref_dirs, Emin, bColorbar=True, bKcal=False)` — THE canonical 2D scan comparison: 3 rows (reference / model / error) × one column per list entry, `imshow(E.T, aspect='auto', origin='lower', cmap='bwr', vmin=Emin, vmax=-Emin)`. Energies in eV; the function applies the kcal conversion internally when `bKcal=True` — pass `Emin` already scaled (canonical call: `Emin=np.min(Erefs)*fit.ev2kcal`).
- `fit.plot_Epanels(...)`, `fit.plot_Epanels_diff_separate(...)` — variants of the above.
- `fit.slice_and_reshape(Es, marks, angle_data)` — canonical flat-per-sample → per-scan-grid reshape. Returns list of 2D arrays `[iy, ix]` NaN-padded.
- `fit.mark_molecule_blocks(comments)` — canonical scan-structure parser: splits samples by molecule (last word of comment) and angle (`parts[8]`), returns `(marks, angle_data)`.

**THE reference example** showing the whole canonical pipeline end-to-end (load → weight → fit → plotEWs → slice_and_reshape → plot_Epanels_diff):
**`tests/tFitREQ/opt_2D_2.py`** — read it before plotting anything. It is NOT legacy — it is the reference usage.

Required setup in caller: `import matplotlib.pyplot as plt; fit.plt = plt` (the module's `plt` handle is `None` until assigned).

## GUI canonical plots (gui_fitreq_pg.py)

- **Tab 1**: 2D energy surfaces Ref/Model/Diff (pyqtgraph `ImageItem`, `axisOrder='row-major'`), plus min-lines `rmin(angle)` / `emin(angle)` via `extract_min_curves` (in `fitreq_backend.py`).
- **Tab 2 — `_update_stacked_1d`**: THE canonical angular/distance 1D profile. Left: `E(angle)` at reference-rmin column. Right: `E(distance)` at reference Emin angle, masked to ≤10 Å. Model decomposed: `E_base` green `#4CAF50` and `E_corr` orange `#FF9800` BOTH filled to zero (`fillLevel=0`, brush alpha 80), drawn base-then-stacked; `E_ref` blue `#2196F3` width 2, `E_model` red `#F44336` width 2 on top. Grid alpha 0.3, legend on. NO manual axis ranges — autoscale always. All components sampled at the SAME reference-rmin column so `eBase + eCorr = eModel` exactly.
- Matplotlib ports exist in `fitreq_backend.py`: `plot_stacked_profiles()` and `plot_min_lines()` — use them for headless work, they are verbatim ports with GUI source citations.

## Established conventions (do not deviate)

- 2D scan energies: symmetric colorscale `vmin=Emin, vmax=-Emin` where `Emin` comes from the reference; `bwr` cmap in the `fit.plot_*` functions, `seismic` in `diagnose_fit.py`. Differences: symmetric ±dmax. Weights/errors: `magma`.
- Grid shifting: `shift_grid()` from `fitreq_backend.py` — reference shifted so far-distance asymptote (nanmin of LAST COLUMN) ≈ 0; the SAME shift then applied to all grids. Never shift each grid by its own asymptote.
- NEVER set manual axis ranges/limits on fit-result plots unless the user explicitly asks.
- NEVER remap polar scan data to Cartesian with `griddata` for plotting — it produces checkerboard artifacts at the repulsive wall. Polar-native display is canonical.

## Scan data format caveats (cost hours — read!)

- The packed scan xyz (e.g. `H2O-D1_H2O-A1.xyz`) contains TWO independent 2D scans in contiguous blocks: rotation about z (x-y plane) and rotation about y (x-z plane), distinguished by the `z`/`y` token in each sample comment (`# n0 3 Etot <E> x0 <dist> z <angle>`). They MUST be gridded and plotted separately — mixing them produces bogus wavy plots.
- Canonical per-plane files exist pre-split: `H2O-D1_H2O-A1-z.xyz` / `H2O-D1_H2O-A1-y.xyz` (in `wb97m-split/` or copied into `wb97m_input/`). Prefer them.
- Comment lines have NO trailing molecule name in these files — `mark_molecule_blocks` splitting-by-molecule only works on concatenated multi-molecule inputs (as in `opt_2D_2.py`); for single-plane files construct `angle_data` directly from angle changes in scan order.
- Within each plane, samples are angle-major: all distances of one angle consecutive.

## Output file caveats

- **`.gitignore` line 90 ignores `*.png` REPO-WIDE** — any plot saved inside the repo cannot be opened via IDE file links. Copy plots to `/tmp/` (e.g. `/tmp/flex_plots/`) and link those, or save outside the repo.
- Always present plots as clickable `<ref_file file="/absolute/path.png" />` links — never bare paths.

## Environment caveat

- `pyBall` exists in BOTH this repo and FireCore. If `PYTHONPATH` has FireCore first, the WRONG pyBall is imported (missing FitREQ functions). Test scripts use `sys.path.insert(0, repo_root)`; when driving manually, use `PYTHONPATH=/home/prokophapala/git/FitHBonds` (prepended, not appended).
