# FitHBonds — Status & Usage Guide

## Overview

FitHBonds is a C++ library with Python bindings for fitting hydrogen bond interaction models (Lennard-Jones, Morse) to quantum chemistry reference data. It was extracted from the larger FireCore repository with minimal dependencies.

---

## What Works

### Core C++ Library (`libFitREQ_lib.so`)

- **Compilation**: Builds successfully as a shared library using `g++ -std=c++20`
- **Atom type loading**: Reads `ElementTypes.dat` and `AtomTypes.dat` parameter files
- **XYZ loading**: Parses multi-sample XYZ files with energy annotations (`Etot` headers)
- **Electron pair generation**: Automatically adds epairs and sigma holes via `MMFFBuilderBase`
- **Energy evaluation**: LJ (`imodel=1`) and Morse (`imodel=2`) models
- **DOF optimization**: Gradient descent and FIRE minimization algorithms
- **OpenMP parallelization**: Multi-threaded sample evaluation

### Python Wrapper (`pyBall.FitREQ`)

- **Library loading**: Automatic `ctypes` loading from `cpp/Build/libs/Molecular/`
- **Type initialization**: `fit.loadTypes()` finds data files relative to module location
- **DOF selection**: `fit.loadDOFSelection()` loads parameter bounds
- **XYZ loading**: `fit.loadXYZ()` with optional epair insertion
- **Energy evaluation**: `fit.getEs()` returns per-sample energies
- **Optimization**: `fit.run()` with GD/MD/FIRE algorithms
- **Utilities**: `atomicUtils` for molecular manipulation

### OpenCL/GPU Path (`pyBall.OCL`)

- **FittingDriver**: Compiles templated OpenCL kernels for energy/derivative evaluation
- **Model macros**: `ENERGY_MorseQ_PAIR`, `ENERGY_LJQH2_PAIR`, `MODEL_MorseQ_PAIR`, etc.
- **Derivative tests**: Compares CPU vs GPU analytical derivatives

### Legacy Streamed Linear Epair Correction Fitting

- **C++ streamed normal equations**: `buildNormalEqs_Epair()` accumulates `A^TWA`, `A^Twb`, `sumWB2` directly in C++ — no design matrix materialized
- **Per-type column mapping**: `buildPairFits()` assigns `npow` columns per epair type (not per epair–atom pair), matching the model's per-type coefficient structure
- **Single source basis**: `getEpairSR()` is the only basis function implementation — used by both model evaluation (`evalExampleDerivs_*_SR`) and fitting (`evalSampleCorrectionPhi`). Deprecated `Basis_Epair*` structs are kept for reference only.
- **Baseline energy**: `evalSampleBaseAtoms()` computes real-real Morse+Coulomb + epair-real Coulomb (using `fillTempArrays` charges), matching the model exactly
- **Epair–epair skipped**: All three functions (`evalSampleBaseAtoms`, `evalSampleCorrectionPhi`, `evalExampleDerivs_*_SR`) consistently skip epair–epair pairs
- **Consistency guarantee**: `Emodel = Ebase + phi^T x` holds to machine precision (~1e-15), verified by `verify_consistency.py`
- **Python solver**: `tests/tFitREQ/linear_fit.py` — diagonal-prior `linear_solve()`, NNLS, conditioning report, RSS diagnostics
- **Parity test**: `test_linear_epair_headless.py` verifies streamed normal equations match explicit Python matrix construction
- **Diagnostic scripts**: `diagnose_fit.py` (headless fit + plots), `verify_consistency.py` (Emodel = Ebase + phi^T x check)

This is a legacy/diagnostic linear path.  The current production campaign below
instead optimizes factorized atomic Hcorr and Epair factors with sign-constrained
Gauss-Newton updates, preserving the physical product mixing rule.

### Headless Variable-Projection Campaign

- **Current input source**: `inputs/` is deployment-provided; local development uses a `REFERENCE` symlink and cluster staging dereferences it into scratch.
- **Runtime type tables**: production campaign scripts use `data/hbond/AtomTypes.dat` and `data/hbond/ElementTypes.dat`, which include typed epairs such as `E_O_3` and `E_H_O`.
- **Per-system wrapper**: `scripts/run_hbond_varpro_scan.sh` derives scan sections and active atom types from `sysname`.
- **Resumable scan cache**: `scripts/hbond_varpro_scan.py` skips valid existing `results/*.npz` files unless `--force` is used.
- **Fitter**: `scripts/hbond_mixing_gn.py` supports joint Hcorr/Epair fitting, Hcorr-only, Epair-only, and baseline-only modes.
- **Explicit starts**: `run_hbond_varpro_scan.sh` accepts `h_start_values`, `epair_start_values`, and `start_label`; `hbond_mixing_gn.py` accepts `--epair TYPE=VALUE` and `--epair TYPE[TERM]=VALUE` for SR4-style multi-term starts.
- **Scanned SR families**: default production scans use `sr1` through `sr8`; `sr9` is omitted because it is identical to `sr3` for the current smooth-cutoff form.
- **Ranking**: `ranking.dat` uses section-balanced diagnostics from `hbond_scoring.py`, including well-count failures, well-position/depth scores, map/low/fit RMSE, and unsafe-score penalties.
- **Plotting**: `plot_hbond_varpro.py` renders ranked `nearmin` and `symmetric` PNGs and removes stale `rank*.png` files that no longer correspond to the selected ranking set.
- **Bookkeeping**: `doc/bookkeeping_fit_hbonds.md` records current data paths, result directories, result counts, batch-log completion timestamps, and restart commands.
- **Current campaign plan**: Morse-only coarse branches retain `(Hcorr, SR, Ecut, SRcut)` separately, followed by two bounded axial `Lepairs`/`R0`/`kMorse` refinements and mixed-start basin checks for the strongest branches.
- **Next physical extensions**: FireCore-parity Buck and LJ* baselines; per-Epair-type `Lepairs` and radial `R0`; then per-atom-type or pair `kMorse` with an explicit mixing rule.  See the future-development plan in `doc/bookkeeping_fit_hbonds.md`.

### Relaxation (Iterative Gradient Descent) — Parity with Linear Fit

- **Shared weighting**: Both linear fit and relaxation use the same `compute_fit_weights()` (Boltzmann × soft-clamp) with the same GUI controls (kT, clamp start, clamp max)
- **Shared filter**: Both paths set the same `EmodelCut`/`EmodelCutStart` via `fit.setFilter()`
- **Weight normalization**: Relaxation normalizes by `invWsum` (gradient descent stability); linear fit uses raw weights (scale-invariant normal equations). Both are correct.
- **DOF subset selection**: Relaxation uses a separate template file (`dofSelection_H2O_MorseSR_relax.dat`) filtered by a text selector (e.g., `O_3{R,H},H_O{E,H}`), keeping the linear-fit DOF mapping untouched
- **State isolation**: `run_relax()` saves current parameters, loads a temporary filtered DOF file, runs relaxation, then restores the linear-fit DOF file in a `finally` block
- **Persistent weighted-error display**: `Σ weighted |error|` label always visible in controls panel; `Σw|error|` in every third-panel title mode
- **C++ getter fix**: `getTypeFromDOFs()` correctly syncs DOF array → `typeREQs` → output buffer, preventing parameter zeroing after relaxation

### Test Scripts

| Script | Status | Notes |
|--------|--------|-------|
| `test_linear_epair_headless.py` | Works | Headless parity test for streamed epair normal equations |
| `verify_consistency.py` | Works | Checks Emodel = Ebase + phi^T x to machine precision |
| `diagnose_fit.py` | Works | Headless fit + diagnostic plots (weighted/unweighted error) |
| `opt_mini.py` | Works | CPU-only optimization; blocks on `plt.show()` |
| `check_fitREQ_ocl_cpp_derivs_.py` | Partial | CPU path works; GPU path needs matching XYZ/DOF data |
| `check_fitREQ_ocl_cpp.py` | Partial | Needs matching atom types in XYZ and DOF file |
| `check_fitREQ_derivs_ocl.py` | Partial | OCL derivative comparison |
| `plot_ocl_energy.py` | Partial | Needs appropriate XYZ/DOF files |
| `opt_2D_2.py` | Partial | Needs reference data directory |

---

## How to Use

### Quick Start — CPU Energy Evaluation

```python
import sys
sys.path.insert(0, '/path/to/FitHBonds')
from pyBall import FitREQ as fit
import numpy as np

# 1. Load atom type parameters
fit.setVerbosity(0)
fit.loadTypes()   # Finds data/ElementTypes.dat and data/AtomTypes.dat

# 2. Load DOF selection (parameter bounds)
fit.loadDOFSelection('dofSelection_H2O_Morse.dat')

# 3. Load reference geometries
nbatch = fit.loadXYZ('dimer_scan.xyz', bAddEpairs=True, bOutXYZ=False)

# 4. Read reference energies
Erefs, x0s = fit.read_xyz_data('dimer_scan.xyz')

# 5. Setup model
fit.setup(imodel=1, EvalJ=1, WriteJ=1, Regularize=1)

# 6. Set sample weights and buffers
weights = np.ones(len(Erefs)) * 0.5
fit.setWeights(weights)
fit.getBuffs()
fit.setFilter(EmodelCut=0.5, PrintOverRepulsive=-1, DiscardOverRepulsive=-1)

# 7. Evaluate model
Eerr, Es, Fs = fit.getEs(bOmp=False, bDOFtoTypes=False, bEs=True, bFs=False)
print(f"RMSE: {np.sqrt(np.mean((Es - Erefs)**2)):.4f} eV")

# 8. Optimize parameters
fit.run(iparallel=0, ialg=1, nstep=1000, Fmax=1e-4, dt=0.1, damping=0.1)

# 9. Re-evaluate
Eerr, Es_opt, _ = fit.getEs()
print(f"Optimized RMSE: {np.sqrt(np.mean((Es_opt - Erefs)**2)):.4f} eV")
```

### Building the Shared Library

```bash
cd /path/to/FitHBonds/cpp

# Debug build (default)
cmake -B Build -S .
cmake --build Build -j4

# Release build
 cmake -B Build -S . -DRELEASE=ON
 cmake --build Build -j4

# With AddressSanitizer
 cmake -B Build -S . -DWITH_ASAN=ON
 cmake --build Build -j4

# With OpenMP
 cmake -B Build -S . -DWITH_OMP=ON
 cmake --build Build -j4
```

The shared library is written to `Build/libs/Molecular/libFitREQ_lib.so`.

### Using the OpenCL Path

```python
from pyBall.OCL.NonBondFitting import setup_driver
from pyBall.OCL.FittingDriver import FittingDriver

# Create driver and compile kernel
drv = setup_driver(model_name='ENERGY_MorseQ_PAIR')

# Load data
drv.load_data('dimer_scan.xyz')
drv.load_dofs('dofSelection.dat')
drv.init_and_upload()

# Evaluate energy
Emols = drv.evaluate_objective(initial_dofs)
```

---

## File Structure

```
FitHBonds/
├── cl/                          # OpenCL kernel files
│   ├── FitREQ.cl
│   └── Forces.cl
├── cpp/
│   ├── Build/libs/Molecular/    # Compiled shared library
│   ├── common_resources/          # Symlinks to data/ and cl/
│   ├── libs/FitREQ_lib.cpp      # C++ library entry point
│   ├── math/                    # Math headers (Vec3, Mat3, etc.)
│   └── molecular/               # Molecular headers (FitREQ, MMFF, Atoms)
├── data/
│   ├── AtomTypes.dat            # MMFF atom type parameters
│   ├── ElementTypes.dat         # Element parameters
│   └── hbond/                   # H-bond runtime type tables for headless scans
├── inputs/                     # Deployment-provided scan directory
├── scripts/                     # Headless campaign, scoring, refinement, plotting
├── work/hbond_varpro/           # Cached per-system results/logs/rankings/plots
├── doc/                         # This documentation
├── pyBall/                      # Python package
│   ├── FitREQ.py                # Main Python wrapper
│   ├── atomicUtils.py           # Molecular utilities
│   ├── cpp_utils_.py            # C++ compilation/loading utilities
│   ├── elements.py              # Periodic table data
│   └── OCL/                     # OpenCL Python wrappers
│       ├── FittingDriver.py
│       ├── NonBondFitting.py
│       ├── OpenCLBase.py
│       └── clUtils.py
└── tests/tFitREQ/               # Test scripts and DOF selections
    ├── dofSelection_*.dat       # DOF parameter bounds
    └── *.py                     # Test scripts
```

---

## What Still Needs to Be Done

### 1. Data File Compatibility

**Problem**: The DOF selection files (`dofSelection_H2O_Morse.dat`, etc.) specify atom types for a specific system (e.g., H₂O), but the available XYZ files are mixed complexes (`C4H3NO2-D1_H2O-A1.xyz`, etc.) with additional atom types.

**Impact**: `fit.setup()` works, but OpenCL `FittingDriver` fails with:
```
prepare_host_data() ERROR: len(dof_to_atom_list)==0 => Exiting.
```

**Solution needed**:
- Create DOF selection files matching the mixed complexes, **or**
- Filter XYZ files to only include atom types present in the DOF file, **or**
- Use pure H₂O dimer XYZ files with the H₂O DOF files

### 2. Missing Reference Data

Some test scripts reference data not present in this repo:
- `opt_2D_2.py`: `ref_path = "/home/prokop/Desktop/CARBSIS/PEOPLE/Paolo/FitREQ/DFT_2D/"`
- `opt_mini.py`: `input_2CH2NH.xyz`, `dofSelection_CH2NH_LJ.dat`
- `check_fitREQ_energy_ocl.py`: `HHalogens/porcessed/HBr-D1_HBr-A1.xyz`
- Older docs/scripts may mention `tests/tFitREQ/wb97m_input/`, but the current headless campaign uses the root-level `inputs/` scan directory.

**Solution**: Copy from FireCore or generate matching test data.

### 3. Hardcoded GUI Dependencies

Scripts like `opt_mini.py` call `plt.show()` which blocks execution in headless environments.

**Workaround**: Set `fit.plt = None` or use `MPLBACKEND=Agg`.

### 4. Format Warnings in C++

`sscanf`/`printf` format specifier warnings (`%i` for `uint8_t*`, `%p` for `std::vector`). These are cosmetic but should be cleaned up for C++20 compliance.

### 5. CMake Build System

The original FireCore uses `make`; a dedicated `CMakeLists.txt` for FitHBonds alone would be cleaner.

### 6. Additional Test Scripts Needed

| Script | Source | Status |
|--------|--------|--------|
| `opt_2D.py` | FireCore | Not copied |
| `check_fitREQ_derivs.py` | FireCore | Not copied |
| `check_fitREQ_ocl_cpp copy.py` | FireCore | Not copied |
| `test_export.py` | FireCore | Not copied |
| `fit_manual*.py` series | FireCore | Not copied |

---

## Known Limitations

- **C++20 required**: `std::unordered_set::contains()` is used in `MMFFBuilderBase.h`
- **OpenCL optional**: CPU path works without pyopencl; GPU path requires it
- **Single-threaded library loading**: `ctypes.CDLL` with `RTLD_LOCAL` prevents multiple loads
- **No automatic recompilation**: Set `CPP_RECOMPILE=1` or delete `.so` to force rebuild

---

## Quick Verification

```bash
cd /path/to/FitHBonds

# Test C++ library compilation
python3 -c "
import sys; sys.path.insert(0, '.')
from pyBall import FitREQ as fit
fit.loadTypes()
print('Library OK')
"

# Test with actual data
python3 -c "
import sys; sys.path.insert(0, '.')
from pyBall import FitREQ as fit
fit.loadTypes()
fit.loadDOFSelection('tests/tFitREQ/dofSelection_H2O_Morse.dat')
fit.loadXYZ('inputs/H2O-A1_H2O-D1-y.xyz', bAddEpairs=True)
Erefs, x0s = fit.read_xyz_data('inputs/H2O-A1_H2O-D1-y.xyz')
fit.setup(imodel=1, EvalJ=1, WriteJ=1, Regularize=1)
Eerr, Es, Fs = fit.getEs()
print(f'Loaded {len(Erefs)} samples, RMSE = {((Es - Erefs)**2).mean()**0.5:.3f} eV')
"
```
