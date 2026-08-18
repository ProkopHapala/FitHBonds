# FitHBonds Bookkeeping

Last checked: 2026-07-17. Paths below are relative to the FitHBonds repository
root unless explicitly marked as historical or deployment-specific.

This file collects the practical locations for inputs, scripts, generated results,
logs, plots, and restart commands for the `FIT/from_prokop/FitHBonds` H-bond
fitting work.

## Project Roots

| Item | Path | Notes |
|---|---|---|
| FitHBonds nested repo | `FIT/from_prokop/FitHBonds/` | Has its own `.git`; separate from the larger `HBOND` tree. |
| Runtime type tables | `data/hbond/` | Validated H-bond tables used by the headless campaign scripts. |
| Legacy/general type tables | `data/AtomTypes.dat`, `data/ElementTypes.dat` | Kept for older GUI/tests. |
| Small molecule examples | `data/mol/`, `data/xyz/` | Local molecule/reference examples, not the main scan dataset. |
| C++ shared library | `cpp/Build/libs/Molecular/libFitREQ_lib.so` | Loaded by `pyBall/FitREQ.py`. |
| Python package | `pyBall/` | `ctypes` wrapper and OpenCL helpers. |
| Campaign scripts | `scripts/` | Main headless scan, plotting, scoring, and holiday/refinement drivers. |
| Documentation | `doc/` | Status notes, debug reports, plans, and this bookkeeping file. |

## Input Data

The main scan input directory is `inputs/`.  It is deployment-provided: local
development uses a symlink into `REFERENCE`, while the cluster job dereferences
it into scratch with `rsync -L` before fitting.

```text
inputs -> <wB97M scan directory>
```

This symlink currently exposes 576 `.xyz` files. Four of those are
`*_epairs.xyz` helper files; the runner usually consumes the non-epair `.xyz`
files and asks the C++ loader to add epairs with `bAddEpairs=True`.

The scan file naming convention is:

```text
<mol1>-<site1>_<mol2>-<site2>-<axis>.xyz
```

Examples:

```text
H2O-A1_H2O-D1-y.xyz
C4H3NO2-D1_HCOOH-A2-z.xyz
NH3-D1_HF-A1-y.xyz
```

The historical/external reference source noted in `README.md` is:

```text
/home/prokop/Desktop/CARBSIS/PEOPLE/Paolo/HbondFit_small_mols_2025_08_15/
```

Relevant source subdirectories from that external layout:

| External path | Meaning |
|---|---|
| `confs/wb97m-split/` | Primary wB97M-V split XYZ scan files. |
| `confs/b3lyp/` | B3LYP XYZ scan files. |
| `confs/wb97m/` | wB97M unsplit XYZ files. |
| `confs/wb97m-esym/` | wB97M with energy symmetrization. |
| `data/DFT-wb97m/` | Processed wB97M `.dat`/`.npz` energy grids. |
| `data/DFT-b3lyp/` | Processed B3LYP `.dat`/`.npz` energy grids. |
| `data/dftbp/`, `data/gfn2-xtb/` | Semi-empirical comparison data. |

Older FireCore scripts also reference:

```text
/home/prokop/Desktop/CARBSIS/PEOPLE/Paolo/FitREQ/DFT_2D/
```

## Runtime Parameters

The headless production scripts use:

```text
data/hbond/AtomTypes.dat
data/hbond/ElementTypes.dat
```

Important note from `data/hbond/README.md`: these H-bond tables include typed
epair entries such as `E_O_3` and `E_H_O`. The older general-purpose tables in
`data/` do not provide those entries and should not be substituted for the
headless campaign.

The active atom-type mapping used by `scripts/run_hbond_varpro_scan.sh` is:

| Molecule | Active types |
|---|---|
| `C4H3NO2` | `N_3 H_N O_2` |
| `C4H5N` | `N_R H_N` |
| `C5H5N` | `N_R` |
| `CH2NH` | `N_2 H_N` |
| `CH2O` | `O_2` |
| `H2O` | `O_3 H_O` |
| `HBr` | `Br H_Br` |
| `HCl` | `Cl H_Cl` |
| `HCN` | `N_1 H_C1` |
| `HCONH2` | `O_2 N_3 H_N` |
| `HCOOH` | `O_2 O_3 H_O` |
| `HF` | `F_ H_F` |
| `NH3` | `N_3 H_N` |

## Main Scripts

| Script | Purpose |
|---|---|
| `scripts/hbond_mixing_gn.py` | Fits sign-constrained, factorized atomic Hcorr and Epair factors by Gauss-Newton. Writes one compressed `.npz` result. |
| `scripts/hbond_varpro_scan.py` | Enumerates basis/L/R/cutoff tasks, caches each `.npz`, and writes `ranking.dat`. |
| `scripts/run_hbond_varpro_scan.sh` | Self-contained per-system wrapper; derives sections and active atom types from `sysname`. |
| `scripts/run_hbond_varpro_all_homopairs.sh` | Sequential production driver over the supported homopairs. |
| `scripts/run_hbond_holiday_campaign.sh` | Conservative multi-stage Morse campaign: coarse branches, two axial refinements, mixed-start basin checks, then plots. |
| `scripts/hbond_refine_campaign.py` | Selects branch-preserving axial refinement and fractional mixed-start calls from cached `.npz` results. |
| `scripts/hbond_scoring.py` | Ranking/scoring helpers used by scan and refinement scripts. |
| `scripts/plot_hbond_varpro.py` | Renders cached `.npz` results into ranked PNG plots without rerunning fits. |

### Fit Weights

The headless variable-projection fit uses the same section-wise exponential
weighting function as the FireCore fitting scripts. Each scan section is
normalized independently to its own DFT minimum:

```text
w_exp = exp[-alpha (Eref - Emin) / |Emin|]
```

The numerical controls are `energy_cut`, `weight_alpha`, and
`weight_amplitude`. Only finite samples satisfying `Eref <= energy_cut` enter
the fit. Within that set the final weight is

```text
w = 1 + weight_amplitude * (w_exp - 1)
```

Thus `weight_amplitude=0` gives uniform selected weights (the historical
strict-cut behaviour), while the default `weight_amplitude=1` gives the full
exponential weights. A high `energy_cut` effectively disables the hard cut.
The Gauss-Newton solve, diagnostic relaxed pair products, and line search all
use the same weights. The geometry/minline ranking remains deliberately
separate from this fitting objective.

### Submitted Holiday Campaign

The submitted cluster campaign is capped at roughly 19,000 Morse fits.  It
starts one independent branch for every `Hcorr H1/H2`, `Ecut=2/5 kcal/mol`, SR
family `SR1--SR8`, and `SRcut=3/5/7 Ang` combination.  The stage-0 grid uses
`Lepairs=0.8/1.0/1.2 Ang`, `R0=0.5/1.0 Ang` (one redundant R0 omitted for
SR4), and `kMorse=1.7`.

Stages 1 and 2 each retain every discrete branch and evaluate bounded axial
perturbations of `Lepairs`, `R0`, and `kMorse`; they do not form a Cartesian
product.  Stage 3 runs eight fractional mixed low/high atomic-H and Epair
starts for the eight strongest refined branches.  Plotting runs only after all
three stages complete for a system.

## Supported Production Systems

The production homopair list is:

```text
C4H3NO2-C4H3NO2
CH2NH-CH2NH
H2O-H2O
HBr-HBr
HCl-HCl
HCN-HCN
HCONH2-HCONH2
HCOOH-HCOOH
HF-HF
NH3-NH3
```

`work/hbond_varpro-v2-channelwise-20260717-115227/` also contains an older
archived channelwise run, including `CH2NH-H2O`, smoke/test directories, and
per-system `ranking.dat` files.

## Output Layout

The main active result root is:

```text
work/hbond_varpro/<system>/
```

Each system directory contains:

| Path | Contents |
|---|---|
| `results/*.npz` | Cached fit results, one file per model/basis/parameter combination. |
| `logs/*.log` | Captured stdout/stderr from each individual fit task. |
| `ranking.dat` | Sorted score table for all valid cached `.npz` results in that system. |
| `plots/*.png` | Rendered ranked diagnostics from `plot_hbond_varpro.py`. |
| `holiday-stage1.sh` | Generated refinement commands, if holiday campaign reached stage 1. |
| `holiday-stage2.sh` | Generated second, finer axial-refinement commands. |
| `holiday-stage3.sh` | Generated fractional mixed-start basin-check commands. |

The `.npz` result files written by `hbond_mixing_gn.py` include these key arrays:

```text
section, h_names, h_values, h_initial,
epair_names, epair_values, epair_initial, epair_factor_terms,
epair_columns, epair_coefficients,
reference, baseline, model, fit_mask, fit_weights, fit_weighted_rmse,
sample_section, sample_angle, sample_distance,
basis, lepairs, r0, cutoff, h_kind, k_morse, energy_cut,
weight_scheme, weight_alpha, weight_amplitude,
model_kind, epair_type, host_type, basis_term
```

`ranking.dat` columns begin with:

```text
rank geom_fail missing_bound model_only_wells rmin_rmse_Ang rmin_penalty
well_count_mismatch well_position_score well_depth_score emin_rmse_kcal
map_rmse_kcal low_rmse_kcal unsafe_score fit_rmse_kcal nfit nbound
basis Lepairs R0 cutoff result
```

## Archived Pre-Holiday Results Snapshot

Checked on 2026-07-17 before the submitted cluster campaign. These counts and
the H2O example are archival, not a description of the next campaign output.

| System | Results | Logs | Plots | Ranking |
|---|---:|---:|---:|---|
| `C4H3NO2-C4H3NO2` | 432 | 648 | 48 | yes |
| `CH2NH-CH2NH` | 432 | 648 | 48 | yes |
| `H2O-H2O` | 650 | 650 | 52 | yes |
| `HBr-HBr` | 652 | 652 | 48 | yes |
| `HCN-HCN` | 432 | 648 | 48 | yes |
| `HCONH2-HCONH2` | 432 | 648 | 48 | yes |
| `HCOOH-HCOOH` | 432 | 648 | 48 | yes |
| `HCl-HCl` | 651 | 651 | 48 | yes |
| `HF-HF` | 648 | 648 | 48 | yes |
| `NH3-NH3` | 648 | 648 | 48 | yes |

Latest batch logs:

```text
work/batch_logs/all-homopairs.log      finished NH3-NH3 on Thu 16 Jul 2026 16:20:47 CEST
work/batch_logs/all-homopairs-v2.log   finished all homopairs on Fri 17 Jul 2026 10:48:06 CEST
work/batch_logs/all-homopairs-v3.log   finished all homopairs on Fri 17 Jul 2026 15:55:53 CEST
```

Example current best result for `H2O-H2O` from
`work/hbond_varpro/H2O-H2O/ranking.dat`:

```text
rank 1:
  basis/result: sr3, L=1.000, R0=0.500, cutoff=3.000
  file: v1__H0p20__sr3__L1p000__R0p500__C3p000.npz
  fit_rmse_kcal: 0.49478689
  low_rmse_kcal: 0.33194076
  map_rmse_kcal: 0.37724383
```

## Restart And Inspection Commands

Run one system, all default scan+plot tasks:

```bash
cd /path/to/FitHBonds
sysname=H2O-H2O workers=16 task=all task_label=v4 scripts/run_hbond_varpro_scan.sh
```

Run only fitting for one system:

```bash
cd /path/to/FitHBonds
sysname=H2O-H2O workers=16 task=fit task_label=v4 scripts/run_hbond_varpro_scan.sh
```

Run the same scan with full FireCore-style exponential weights inside `Ecut`:

```bash
cd /path/to/FitHBonds
sysname=H2O-H2O workers=16 task=fit task_label=v4 \
  weight_amplitude=1 weight_alpha=4 energy_cut=5 \
  scripts/run_hbond_varpro_scan.sh
```

Run a custom explicit start vector instead of scalar `h_scales`:

```bash
cd /path/to/FitHBonds
sysname=H2O-H2O workers=16 task=fit task_label=v4custom start_label=from_best \
  h_start_values='O_3=-0.20 H_O=0.20' \
  epair_start_values='E_O_3=-0.05 E_H_O=0.50' \
  scripts/run_hbond_varpro_scan.sh
```

For multi-term SR4 epair factors, use indexed names:

```bash
epair_start_values='E_O_3[0]=-0.05 E_O_3[1]=0.01 E_H_O[0]=0.50 E_H_O[1]=0.02'
```

Regenerate plots only from cached results:

```bash
cd /path/to/FitHBonds
sysname=H2O-H2O workers=16 task=plot best_n=24 scripts/run_hbond_varpro_scan.sh
```

Run the sequential homopair production driver:

```bash
cd /path/to/FitHBonds
workers=16 task=all task_label=v4 scripts/run_hbond_varpro_all_homopairs.sh
```

Run the conservative holiday campaign:

```bash
cd /path/to/FitHBonds
workers=2 scripts/run_hbond_holiday_campaign.sh
```

Read a system ranking:

```bash
cd /path/to/FitHBonds
less work/hbond_varpro/H2O-H2O/ranking.dat
```

Inspect the best result file quickly:

```bash
cd /path/to/FitHBonds
python3 - <<'PY'
import numpy as np
path = "work/hbond_varpro/H2O-H2O/results/v1__H0p20__sr3__L1p000__R0p500__C3p000.npz"
with np.load(path, allow_pickle=False) as z:
    print(z.files)
    print("basis", z["basis"], "L", z["lepairs"], "R0", z["r0"], "cutoff", z["cutoff"])
    print("H", list(zip(z["h_names"].astype(str), z["h_values"])))
    print("Epair", list(zip(z["epair_names"].astype(str), z["epair_values"])))
PY
```

## Build And Test Pointers

Build the C++ shared library:

```bash
cd /path/to/FitHBonds/cpp
cmake -B Build -S .
cmake --build Build -j4
```

Release/OpenMP variants:

```bash
cmake -B Build -S . -DRELEASE=ON
cmake --build Build -j4
cmake -B Build -S . -DWITH_OMP=ON
cmake --build Build -j4
```

The primary wrapper is `pyBall/FitREQ.py`. It loads type tables, DOF selections,
XYZ scans, and the compiled C++ library.

Useful docs for code status and past debugging:

```text
doc/status.md
doc/debug_reports/
doc/plans/linear_fitting_plan.md
```

## Future Development Plan

The submitted campaign is **Morse-only** and uses one global `Lepairs`, one
shared Epair radial `R0` (not used by SR4), and one global `kMorse`.  The next
steps should retain the present branch-preserving workflow while extending the
physical model in this order:

1. **vdW baseline families:** add Morse, Buck, and LJ* baselines to the
   variable-projection API.  Validate each fixed baseline and each full model
   against FireCore before ranking them together.  Buck additionally needs a
   short-range safety objective that penalizes an attractive model where DFT
   is repulsive; do not hide those samples by filtering on model energy.
2. **Per-Epair-type geometry:** replace the global `Lepairs` with a distance
   per Epair host type, then similarly expose a radial `R0` per Epair type for
   SR1--SR3 and SR5--SR8.  SR4 remains the exception because its two fitted
   terms already define its radial flexibility.
3. **Morse stiffness topology:** generalize global `kMorse` to atom-type or
   pair parameters only after defining and testing the corresponding mixing
   rule.  The same rule must be used by the baseline evaluator, fitting basis,
   and FireCore implementation.
4. **Outer optimization:** keep discrete branches `(vdW, Hcorr, SR, Ecut,
   SRcut)` separate.  Refine continuous parameters with bounded axial or
   trust-region steps, then use fractional mixed low/high starts to identify
   competing sign-preserving basins without a full `2^N` start grid.
5. **Ranking and validation:** compare families only after their internal
   refinement.  Retain geometry/minimum-line, low-energy map, unsafe
   short-range, and scatter diagnostics; add baseline parity tests whenever a
   new physical degree of freedom is introduced.

## Caveats

- `inputs` is a symlink into the large `REFERENCE` tree. A plain `find inputs`
  without `-L` will not list the scan files.
- The nested FitHBonds repo currently has uncommitted script changes. Do not
  clean or reset them unless that is explicitly intended.
- The headless H-bond campaign expects `data/hbond/*`, not the legacy `data/*`
  type tables.
- `hbond_varpro_scan.py` is resumable: it skips valid existing `.npz` result
  files unless `--force` is used.
- Default production scans use `sr1` through `sr8`; `sr9` is not scanned
  because it duplicates `sr3` with the current smooth cutoff.
- Per-task logs are useful for failures; batch logs are useful for knowing
  whether an entire system or production pass completed.
- `tests/tFitREQ/wb97m_input/` is mentioned in older docs, but is not present
  in this checkout. Use `inputs` for the current headless scan workflow.
