# tests/tFitREQ

Test scripts, GUI, and library code for fitting H-bond interaction parameters (Morse + Coulomb + epair short-range corrections) to quantum chemistry reference data.

## Core Library Modules

- **fitreq_backend.py** — Backend logic: `FitReqSession` (XYZ loading, energy evaluation, grid mapping), `compute_fit_weights()` (Boltzmann × soft-clamp), `parse_dof_file()` / `write_dof_file()`, `parse_relax_selection()` (relaxation DOF subset selector parser), `scan_data_dir()`, grid utilities (`shift_grid`, `polar_to_cartesian`, `extract_min_curves`)
- **linear_fit.py** — Linear solver for streamed normal equations: diagonal-prior `linear_solve()`, NNLS (optional scipy), conditioning report, RSS diagnostics from `ATWA`/`ATWb`/`sumWB2`
- **basis_functions.py** — Pure-numpy basis functions for fitting: `smoothstep_down`, `R4blob_pow`, `epair_poly_exp`, `epair_poly_gauss`, `epair_smoothstep_pow`, `epair_fc_lorentz`. No Qt dependency — importable from any context
- **basis_plot_widgets.py** — Reusable PyQtGraph widget for interactive basis function preview. Imports from `basis_functions.py`

## GUI

- **gui_fitreq_pg.py** — Interactive fitting GUI (PyQt5 + pyqtgraph): 2D energy surface plots (Ref/Model/Diff), DOF parameter spin boxes, linear epair fit, relaxation with DOF subset selection, weighted-error display, basis function preview. CLI: `--data-dir`, `--dof-file`, `--relax-dof-file`, `--xyz`, `--show`
- **plot_basis_functions.py** — Thin launcher for the basis function preview widget from `basis_plot_widgets.py`

## Shell Scripts

- **run.sh** — Compiles C++ library (`make -j4 FitREQ_lib`), then runs `test_linear_epair_headless.py`. Edit to uncomment other scripts
- **run_gui.sh** — Compiles C++ library (opt or ASAN build), then launches `gui_fitreq_pg.py` with the correct data directory. Supports `ASAN=1` environment variable for AddressSanitizer builds

## Verification & Consistency Tests

- **test_linear_epair_headless.py** — Headless parity test: verifies C++ streamed normal equations (`buildNormalEqs_Epair`) match explicit Python matrix construction. 7 test cases covering weight handling, basis types, multi-sample systems
- **verify_consistency.py** — Checks that `Emodel = Ebase + φ^T x` holds to machine precision (~1e-15), both with zero and non-zero coefficients. Fundamental consistency guarantee between fit objective and model evaluation
- **test_type_params.py** — Prints present atom types and their REQH parameters from a loaded session. Quick sanity check for type mapping

## Diagnostic Scripts

- **diagnose_fit.py** — Headless full-pipeline diagnostic: loads system, computes weights, builds normal equations, solves linear fit, applies coefficients, evaluates before/after error, produces diagnostic plots (weighted/unweighted error, coefficient table). CLI args for kT, clamp, kMorse, basis
- **debug_relaxation.py** — Focused pre-run diagnostic for relaxation: prints DOF file contents, sample type table, epair geometry (min epair–atom distance vs `Lepairs`), initial forces per DOF, optional short relaxation run. CLI: `--dof {old,new,linear}`, `--run`, `--ialg`, `--nstep`
- **diag_zdirection.py** — Compares y vs z direction linear fit for H2O+H2O system. Reproduces GUI's exact weight computation and fit flow to isolate direction-specific issues
- **diag_zdirection2.py** — Full diagnostic with overlap detection: reproduces GUI flow exactly (load, evaluate, fit), detects epair–atom geometric overlaps that cause Coulomb singularities

## Minimal Evaluation Tests

- **test_eval.py** — Loads a session and evaluates model energy. Simplest smoke test for the loading + evaluation pipeline
- **test_eval2.py** — Evaluates model at DOF start values and prints grid statistics. Verifies energy evaluation produces finite values
- **test_eval3.py** — Sets DOFs to different values and evaluates, checking that model energy changes. Verifies DOF → model sensitivity
- **test_eval_dofE.py** — Same as `test_eval2.py` but with `test_dof_E.dat` (only E-component DOFs). Isolates E-component fitting behavior

## OpenCL / GPU Tests

- **check_fitREQ_ocl_cpp.py** — Compares OpenCL GPU energy evaluation against CPU `getEs()`. Tests energy parity for different models (LJ, Morse)
- **check_fitREQ_ocl_cpp_derivs_.py** — Compares OpenCL GPU analytical derivatives against CPU derivatives. Plots force comparison
- **check_fitREQ_derivs_ocl.py** — OCL derivative comparison with argparse-based configuration. Tests multiple model macros (`ENERGY_MorseQ_PAIR`, `ENERGY_LJQH2_PAIR`, etc.)
- **check_fitREQ_energy_ocl.py** — OCL energy evaluation with 2D imshow visualization. Uses `run_energy_imshow` from `NonBondFitting`
- **plot_ocl_energy.py** — Plots OCL-computed energy surface as 2D imshow. Standalone visualization tool

## Legacy / Standalone Optimization

- **opt_mini.py** — CPU-only optimization with matplotlib visualization. Blocks on `plt.show()`. Uses `input_2CH2NH.xyz` and `dofSelection_CH2NH_LJ.dat` (not in repo)
- **opt_2D_2.py** — **REFERENCE EXAMPLE of the canonical plotting pipeline** (NOT legacy in that respect): shows end-to-end usage of `fit.plotEWs()`, `fit.mark_molecule_blocks()` + `fit.slice_and_reshape()` + `fit.plot_Epanels_diff()` from `pyBall/FitREQ.py`. Read this before writing any fit-result plotting — see `doc/AGENTS/plotting_conventions.md`. Otherwise: 2D optimization with reference data from external path, blocks on `plt.show()`, needs `ref_path` directory
- **split_scan_imshow_new.py** — Splits multi-sample XYZ scan files into 2D grids and visualizes with matplotlib imshow. Data preprocessing / visualization tool
- **add_charges.py** — Utility to add RESP charges to XYZ files for halogen-bond systems (HF, HCl, HBr). Modifies atom type parameters

## DOF Selection Files

- **dofSelection_H2O_MorseSR.dat** — Original DOF file with per-epair-type parameters (E_HO, E_O3). Uses old naming convention
- **dofSelection_H2O_MorseSR_EhE.dat** — DOF file with generic epair types (E, E_h) instead of per-acceptor types
- **dofSelection_H2O_MorseSR_linear.dat** — Linear-fit DOF file: R and E components of E and E_h types (the two polynomial coefficients). Q fixed (Coulomb singularity), H clamped to near-zero
- **dofSelection_H2O_MorseSR_relax.dat** — Relaxation DOF template: all components (R, E, H) for E_h, E, O_3, H_O with wider bounds. The GUI text selector filters this file at runtime
- **test_dof_E.dat** — Minimal DOF file with only E-component DOFs, used by `test_eval_dofE.py`
