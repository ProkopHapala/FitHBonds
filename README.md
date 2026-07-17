# FitHBonds

Hydrogen bond interaction model fitting — extracted from the [FireCore](https://github.com/ProkopHapala/FireCore) molecular simulation framework with minimal dependencies.

This repository provides tools for fitting classical force-field parameters (Lennard-Jones and Morse potentials) to quantum-chemistry reference data of hydrogen-bonded dimers. It supports both CPU evaluation via a C++ shared library and GPU evaluation via OpenCL kernels.

## What this repo does

Given a set of dimer interaction energy curves (e.g., from DFT / wB97M-V), FitHBonds:
1. **Builds molecular topology** — adds bonds, electron pairs, and sigma holes automatically
2. **Evaluates interaction energies** using LJ or Morse models with hydrogen-bond corrections
3. **Optimizes force-field parameters** (REQH: Radius, Energy, charge, H-bond strength) to minimize the RMS error vs reference
4. **Compares CPU and GPU results** — analytical derivatives checked against numerical finite differences
5. **Linear epair correction fitting** — streamed normal equations for finite-support electron-pair short-range corrections on top of a fixed atom-only Morse+Coulomb baseline (no design matrix materialized)
6. **Runs resumable headless H-bond campaigns** — variable-projection scans over SR basis families, H-correction variants, Morse stiffness, epair length, R0, and cutoff values, with per-system cached `.npz` results, ranking tables, and plots.

The code is header-only C++ (except the single `FitREQ_lib.cpp` wrapper) with Python bindings via `ctypes`.

## Two executable entry points

### 1. C++ shared library (`libFitREQ_lib.so`) — CPU path

This is the primary entry point. Python loads the compiled shared library and calls C++ functions directly.

```python
from pyBall import FitREQ as fit

fit.loadTypes()                                    # load ElementTypes.dat / AtomTypes.dat
fit.loadDOFSelection('dofSelection_H2O_Morse.dat')  # parameter bounds
fit.loadXYZ('dimer_scan.xyz', bAddEpairs=True)     # load reference geometries
fit.setup(imodel=1, EvalJ=1, WriteJ=1)             # choose LJ (1) or Morse (2)
Eerr, Es, Fs = fit.getEs()                          # evaluate all samples
fit.run(nstep=1000, Fmax=1e-4)                     # optimize DOFs
```

Key files:
- `cpp/libs/FitREQ_lib.cpp` — C++ library source
- `pyBall/FitREQ.py` — Python `ctypes` wrapper
- `cpp/Build/libs/Molecular/libFitREQ_lib.so` — compiled shared library

### 2. OpenCL GPU kernels (`pyBall.OCL`) — GPU path

For much faster energy/derivative evaluation on GPU. The OpenCL driver compiles templated kernels from `cl/Forces.cl` and `cl/FitREQ.cl`.

```python
from pyBall.OCL.NonBondFitting import setup_driver
from pyBall.OCL.FittingDriver import FittingDriver

drv = setup_driver(model_name='ENERGY_MorseQ_PAIR')
drv.load_data('dimer_scan.xyz')
drv.load_dofs('dofSelection.dat')
drv.init_and_upload()

# Evaluate energy for given DOF values
Emols = drv.evaluate_objective(initial_dofs)
```

Key files:
- `cl/FitREQ.cl` / `cl/Forces.cl` — OpenCL kernel templates
- `pyBall/OCL/FittingDriver.py` — OpenCL driver
- `pyBall/OCL/NonBondFitting.py` — high-level fitting wrappers

### 3. Headless variable-projection campaign scripts

The current production workflow lives in `scripts/` and uses a
deployment-provided `inputs/` scan directory.  Local development may expose it
as a symlink; cluster staging dereferences it into scratch:

```text
inputs -> <wB97M scan directory>
```

Typical commands:

```bash
# One system, fit + plot from cached results where possible
sysname=H2O-H2O workers=16 task=all task_label=v4 scripts/run_hbond_varpro_scan.sh

# All supported homopairs
workers=16 task=all task_label=v4 scripts/run_hbond_varpro_all_homopairs.sh

# Conservative multi-stage holiday campaign
workers=2 scripts/run_hbond_holiday_campaign.sh
```

Main outputs are under `work/hbond_varpro/<system>/`:

- `results/*.npz` — cached fit outputs
- `logs/*.log` — per-fit logs
- `ranking.dat` — section-balanced ranking diagnostics
- `plots/*.png` — rendered ranked diagnostics

See `doc/bookkeeping_fit_hbonds.md` for the current input/result locations,
batch-log timestamps, restart commands, and caveats.

## Build instructions

### Prerequisites
- `g++` with C++20 support (tested on GCC 11+)
- `cmake` >= 3.10
- Python 3 with `numpy` and `matplotlib`
- Optional: `pyopencl` for GPU acceleration

### Build the C++ library

```bash
cd cpp

# Debug build (default)
cmake -B Build -S .
cmake --build Build -j4

# Release build (optimized)
cmake -B Build -S . -DRELEASE=ON
cmake --build Build -j4

# With AddressSanitizer (debug memory issues)
cmake -B Build -S . -DWITH_ASAN=ON
cmake --build Build -j4

# With OpenMP (multi-threaded evaluation)
cmake -B Build -S . -DWITH_OMP=ON
cmake --build Build -j4
```

The shared library is written to `cpp/Build/libs/Molecular/libFitREQ_lib.so`.

## Running tests

### Quick verification (CPU only)

```bash
cd /path/to/FitHBonds
python3 -c "
import sys; sys.path.insert(0, '.')
from pyBall import FitREQ as fit
fit.loadTypes()
fit.loadDOFSelection('tests/tFitREQ/dofSelection_H2O_Morse.dat')
fit.loadXYZ('inputs/H2O-A1_H2O-D1-y.xyz', bAddEpairs=True)
Erefs, x0s = fit.read_xyz_data('inputs/H2O-A1_H2O-D1-y.xyz')
fit.setup(imodel=1, EvalJ=1, WriteJ=1, Regularize=1)
Eerr, Es, Fs = fit.getEs()
import numpy as np
print(f'Loaded {len(Erefs)} samples, RMSE = {np.sqrt(np.mean((Es - Erefs)**2)):.3f} eV')
"
```

### Linear epair fitting test (`test_linear_epair_headless.py`)

Headless parity test verifying streamed C++ normal equations match explicit Python matrix construction.

```bash
cd tests/tFitREQ
./run.sh   # builds C++ lib and runs the headless test
```

The Python solver (`linear_fit.py`) provides diagonal-prior `linear_solve()`, NNLS, conditioning report, and RSS diagnostics.

### Optimization test (`opt_mini.py`)

This is the simplest end-to-end test. It loads a dimer scan, evaluates the model, and optionally optimizes parameters.

```bash
cd tests/tFitREQ
# The script uses matplotlib; for headless runs set:
#   MPLBACKEND=Agg  or  fit.plt = None
python3 opt_mini.py
```

### CPU vs GPU derivative consistency (`check_fitREQ_ocl_cpp_derivs_.py`)

Compares CPU and OpenCL analytical derivatives. Needs matching DOF/XYZ files (same atom types in both).

```bash
cd tests/tFitREQ
python3 check_fitREQ_ocl_cpp_derivs_.py \
    --xyz ../../inputs/H2O-A1_H2O-D1-y.xyz \
    --dof dofSelection_H2O_Morse.dat \
    --npts 10 --morse 1 --verbose 0
```

> **Note**: This script's GPU path currently fails if the XYZ contains atom types not present in the DOF file. Use a matching pure-dimer XYZ (e.g. H₂O–H₂O) for the full CPU+GPU comparison.

## File layout

```
FitHBonds/
├── cl/                          # OpenCL kernel files
│   ├── FitREQ.cl
│   └── Forces.cl
├── cpp/
│   ├── libs/FitREQ_lib.cpp      # C++ library entry point
│   ├── math/                    # Vec3, Mat3, fastmath, etc.
│   ├── molecular/               # Atoms, MMFF, Builder, FitREQ headers
│   ├── CMakeLists.txt           # minimal CMake (RELEASE / ASAN / OpenMP)
│   └── Build/libs/Molecular/    # compiled libFitREQ_lib.so
├── data/
│   ├── AtomTypes.dat            # MMFF atom parameters
│   └── ElementTypes.dat         # Element parameters
├── inputs/                     # deployment-provided wB97M scan directory
├── scripts/                    # headless campaign, scoring, plotting
├── work/hbond_varpro/          # cached campaign results, logs, rankings, plots
├── pyBall/                      # Python package
│   ├── FitREQ.py                # ctypes wrapper for C++ lib
│   ├── atomicUtils.py           # molecular utilities
│   ├── cpp_utils_.py            # C++ compilation helpers
│   └── OCL/                     # OpenCL Python wrappers
├── tests/tFitREQ/               # test scripts + DOF selections
│   ├── dofSelection_*.dat       # DOF bounds
│   └── *.py                     # test scripts
├── tests/RigidAtomHfunc/        # rigid atom angular function tests
│   ├── plot_H2O_sp3.py          # visualize sp3 hybrid orbitals of water
│   ├── vis_local_frames.py      # local frame computation + orbital visualization (matplotlib)
│   ├── orbital_viewer.html      # WebGL interactive viewer for all 5 molecules
│   └── h2o_sp3_viewer.html      # WebGL interactive viewer for water sp3 orbitals
└── doc/
    ├── status.md                # detailed status & known issues
    ├── bookkeeping_fit_hbonds.md # current data/results/restart map
    └── ideas/angular_hbond_model.md  # design: angular H-bond correction model
```

## Known limitations

- **C++20 required**: `std::unordered_set::contains()` is used in `MMFFBuilderBase.h`
- **OpenCL optional**: CPU path works without `pyopencl`; GPU path requires it
- **Data compatibility**: DOF files must match atom types in XYZ files for GPU tests
- **Library reloading**: `ctypes.CDLL` with `RTLD_LOCAL` prevents multiple loads in one Python session

See [doc/status.md](doc/status.md) for the full list of what works, what doesn't, and future todos.

## Angular H-bond correction model

The repository includes a design for **anisotropic H-bond corrections** using per-atom rigid orientations (quaternions) and custom angular basis functions. Each atom carries a local frame aligned with its electron pairs or sigma holes, and the H-bond energy takes the form:

```
E_HB = (c1 + c2 * Y(r̂)) * ρ(|r|)
```

where `Y` is a custom angular function (`f_xz` for 2-epair atoms like O, `f_z2` for 1-epair/sigma-hole atoms like N, Cl) and `ρ` is a radial decay (Slater or Gaussian). For fitting, this is linearized to 4 independent parameters `[a1, a2, a3, a4]` per atom type.

See [doc/ideas/angular_hbond_model.md](doc/ideas/angular_hbond_model.md) for the full design document.


---

## Reference data

The quantum-chemistry reference data (DFT dimer scan energies) is stored externally:

```
/home/prokop/Desktop/CARBSIS/PEOPLE/Paolo/HbondFit_small_mols_2025_08_15/
```

### Directory structure

| Path | Contents |
|---|---|
| `confs/wb97m-split/` | **wB97M-V** XYZ scan files (e.g. `H2O-A1_H2O-D1-y.xyz`) — primary reference |
| `confs/b3lyp/` | **B3LYP** XYZ files (e.g. `C4H3NO2-D1_H2O-A1.xyz`) |
| `confs/wb97m/` | wB97M XYZ (unsplit) |
| `confs/wb97m-esym/` | wB97M with energy symmetrization |
| `data/DFT-wb97m/` | wB97M processed `.dat`/`.npz` energy grids |
| `data/DFT-b3lyp/` | B3LYP processed `.dat`/`.npz` energy grids |
| `data/dftbp/`, `data/gfn2-xtb/`, etc. | Semi-empirical methods for comparison |

Older DFT_2D reference data (used in FireCore `opt_2D_old.py`):
```
/home/prokop/Desktop/CARBSIS/PEOPLE/Paolo/FitREQ/DFT_2D/
```

### Data preprocessing pipeline

The preprocessing scripts live in the [FireCore](https://github.com/ProkopHapala/FireCore) repo (not copied to FitHBonds):

**Step 1 — Add electron pairs to XYZ files:** `tests/tFitREQ/add_epairs.py`

```bash
# Process all .xyz files in a directory:
python tests/tFitREQ/add_epairs.py -i input_dir/ -o output_dir/ --mode epairs --lepair 1.0

# Process one file:
python tests/tFitREQ/add_epairs.py -i scan.xyz -o scan_ep.xyz
```

Core logic in `pyBall/FitREQutils.py`:
- `process_one_file()` — processes an entire XYZ movie frame-by-frame
- `process_frame()` — splits each frame at `n0`, adds epairs to each fragment
- `build_fragment()` — builds `AtomicSystem` with epairs/sigma holes from `AtomTypes.dat`

**Step 2 — Save as `.npz`/`.dat` grids:** `tests/tFitREQ/opt_2D_new.py`

```bash
# Plot reference only and save grids:
python opt_2D_new.py --mode plot -i ../tFitREQ_PN/wb97m-split/H2O-A1_H2O-D1-y.xyz \
    --save-data-prefix out_data --save-fmt both

# Fit and save ref + model + diff grids:
python opt_2D_new.py --mode fit -i ../tFitREQ_PN/wb97m-split/H2O-A1_H2O-D1-y.xyz \
    --save-data-prefix out_data --save-fmt both
```

Output files:
- `out_data__ref.npz` / `out_data__ref.dat` — reference energy grid
- `out_data__model.npz` / `out_data__model.dat` — model energy grid
- `out_data__diff.npz` / `out_data__diff.dat` — difference grid
- `out_data__ref_lines.npz` — minimum energy curves

Saving functions in `pyBall/FitREQutils.py`:
- `save_data()` — saves ref/model/diff grids as `.npz` + `.dat`
- `save_grid_npz()` — `np.savez(filepath, angles=..., distances=..., grid=...)`
- `save_min_lines_npz()` — saves minimum energy curves

### Data flow

```
Raw DFT .xyz files (CARBSIS/.../confs/wb97m-split/)
    │
    ├── add_epairs.py  →  .xyz with epairs added
    │
    └── opt_2D_new.py --mode plot  →  .npz grids (ref only)
        opt_2D_new.py --mode fit   →  .npz grids (ref + model + diff)
```

### Scripts referencing reference data paths

| Script | Path used |
|---|---|
| `opt_mini.py` | `wb97m_input/C4H3NO2-D1_H2O-A1.xyz` (relative, data not in repo) |
| `opt_2D_2.py` | `wb97m_input/` (relative) or `/home/prokop/Desktop/CARBSIS/PEOPLE/Paolo/FitREQ/DFT_2D/` (FireCore version) |
| `run_hbond_varpro_scan.sh` | `inputs/*.xyz`, where `inputs` is the deployment-provided scan directory |
| `hbond_mixing_gn.py` | `--input-dir`, defaulting to `inputs` |
| `opt_2D_new.py` (FireCore) | `../tFitREQ_PN/wb97m-split/` or `/home/prokop/Desktop/CARBSIS/PEOPLE/Paolo/HbondFit_small_mols_2025_08_15/confs/wb97m-split/` |
| `check_fitREQ_energy_ocl.py` | `tests/tFitREQ/HHalogens/porcessed/` (not in repo) |
| `plot_ocl_energy.py` | `wb97m_input/H2O-A1_H2O-D1.xyz` (not in repo) |
