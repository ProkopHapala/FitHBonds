# doc/debug_reports

Chronological reports of debugging sessions — each describes a specific problem, its root cause(s), and the fix applied.

- **2026-07-11_uninitialized_epair_charges_and_gui_plotting_fixes.md** — Non-deterministic garbage model energies from uninitialized epair charges in `addAndReorderEpairs`; grid shifting using wrong axis
- **2026-07-13_linear_fit_weighted_error_discrepancy.md** — Linear fit increased weighted error by 56% due to dual basis implementations, epair–epair interactions in model but not fit, and per-pair vs per-type column mismatch
- **2026-07-13_zdirection_nan_coulomb_overlap.md** — NaN in z-direction fit from Coulomb 1/r singularity at epair–atom geometric overlap; `0 × NaN = NaN` in IEEE 754 bypasses zero-weight filtering
- **2026-07-13_relaxation_dof_subset_selection.md** — Linear-fit ↔ relaxation parity: weighting consistency, `getTypeFromDOFs` parameter zeroing fix, persistent weighted-error display, DOF subset selection with state isolation, permissive parser
