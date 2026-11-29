# Agent Guidelines for FitHBonds

FitHBonds is a scientific software project for fitting H-bond interaction models (Morse, LJ, Coulomb, epair short-range corrections) to quantum chemistry reference data. Numerical correctness, debuggability, and physical consistency, and efficiency are paramount.

## Core Principles

- **KISS** — Simplest solution that works. One-liner > ten-liner.
- **YAGNI** — Surgical edits: touch only what's needed. No unrelated cleanup. Comment out, don't delete. Ask if ambiguous.
- **DRY** — Inventory existing code before writing new. Generalize rather than duplicate. See skill:`code-reuse`.
- **SoC** — Separate compute from plotting (no plotting in core libraries). Separate GUI, CLI, and backend. Thin test scripts call shared modules. See skill:`reusable-architecture`.
- **SSOT** — Single source of truth for each concept. `getEpairSR()` is the only epair basis implementation; `compute_fit_weights()` is the only weight function.
- **Fail Loudly** — No silent fallbacks, catch-all passes, or try-except blocks that mask bugs. Crashes with stack traces > masked bugs. Find root cause, not symptoms.

## Never Do This

- Never delete or rearrange existing code without explicit permission
- Never perform unrelated aesthetic/style edits
- Never apply quick-fixes that hide root causes (e.g., hard-coded outputs)
- Never reinvent functionality already implemented — inventory first
- Never use `exit` in run_command — causes "Exit code could not be determined". Good: `echo "test"`. Bad: `echo "test"; exit 0`
- **Ask, don't guess** — when uncertain, ask the user instead of inferring

## Debugging & Testing

- **Fail loud** — crashes with stack traces > masked bugs. Debug prints gated by verbosity.
- **Numerical range sanity** — check for NaN, infinity, unexpected zeros in calculations.
- **Physical & analytical parity** — define verification *before* coding: `Emodel = Ebase + φ^T x` to machine precision, weighted error reduction after fit, CPU vs GPU energy/derivative parity. See skill:`numerical-parity`, skill:`forcefield-validation`.
- **Run tests after every change** — never claim code works unless tests run successfully. See skill:`running-tests`.
- **Foreground execution** — run tests synchronously with full output. Never use background commands or pipes that hide stdout (`| tail`, `| head`). Full stdout must be visible. See skill:`running-tests`.
- **Test scripts**: `tests/tFitREQ/` — see `tests/tFitREQ/README.md` for per-script descriptions.
- **Visual presentation** — the user reviews results visually. ALWAYS present every generated plot as a clickable `<ref_file file="/absolute/path/to/plot.png" />` link in the final answer (the user does not know how to open files otherwise). Never report a plot only by its bare path in prose. If the plot lives in a gitignored directory (e.g. `out_flex/`), still link it — the link works in the IDE regardless.

## Build & Run

- **Never compile manually using `make` directly** — use provided shell scripts. See skill:`cpp-build`.
  - `tests/tFitREQ/run.sh` — compiles C++ library and runs headless tests
  - `tests/tFitREQ/run_gui.sh` — compiles and launches the GUI (supports `ASAN=1`)
- Scripts handle build symlinks, library paths, and correct working directory.

## Performance & Languages

- **Minimal Python orchestration** — push heavy computations into C++ kernels. Avoid Python loops over samples. See skill:`python-perf`.
- **Flat arrays, cache-aware** — prefer contiguous `double*` in C++ hot paths, preallocate and reuse buffers.
- **C++ style**: use `printf` for debugging over `std::cout`. Prefer plain C arrays in hot paths. Use `Vec3d`/`Quat4d` for vector math. See skill:`cpp-memory`.
- **Doxygen**: use `///`; avoid `/* ... */`.
- **Compact code** — unlimited line length, short names for math symbols (`E`, `dE`, `wi`, `kT`). Inline comments behind the code line.

## Documentation & Navigation

- **Before writing**: search existing implementations. Check `doc/status.md` for what works. See skill:`doc-read-navigate`.
- **After implementing**: update `doc/status.md` and relevant debug reports. See skill:`doc-task-summary`.
- **Debug reports**: `doc/debug_reports/` — one file per debugging session, with problem summary, root causes, fixes, and verification.
- **Common caveats**: `doc/AGENTS/common_caveates.md` — recurring pitfalls (pyqtgraph axis order, grid shifting, etc.). Read before making GUI changes. See skill:`visual-debugging`.
- **Plotting conventions**: `doc/AGENTS/plotting_conventions.md` — MANDATORY reading before ANY plot work. Canonical plotting functions live in `pyBall/FitREQ.py` (`plotEWs`, `plot_Epanels_diff`, `slice_and_reshape`); reference usage is `tests/tFitREQ/opt_2D_2.py`. NEVER write ad-hoc plotting, NEVER set manual axis ranges, NEVER deviate from established colorscales/styles. Also documents: `.gitignore` ignores `*.png` repo-wide (plots must be copied to `/tmp` for clickable links), two-plane scan structure, pyBall/FireCore PYTHONPATH shadowing.
- **Debugging strategy**: `doc/AGENTS/debug_experience_and_stragegy.md` — accumulated debugging experience.
- **Script index**: `tests/tFitREQ/README.md` — what each script does.
- **Dedicated doc work**: OKF format, extract/inline workflows. See skill:`doc-audit`.
- **Shared skills**: skills live in FireCore repo (`/home/prokop/git/FireCore/doc/AGENTS/skills/`). Invoke relevant skill when task matches: `numerical-parity`, `visual-debugging`, `forcefield-validation`, `code-reuse`, `doc-audit`, `running-tests`, `reusable-architecture`, `python-perf`, `cpp-build`, `cpp-memory`, `ctypes-bindings`, `gpu-debug`, `port-to-opencl`.

## FitHBonds-Specific Rules

- **Two-path parity**: Linear fit and relaxation must use the same weights (`compute_fit_weights`), same filter (`setFilter`), same model evaluation. See `doc/debug_reports/2026-07-13_relaxation_dof_subset_selection.md`.
- **Consistency identity**: `Emodel = Ebase + φ^T x` must hold to machine precision. Verify with `verify_consistency.py` after any model change.
- **Epair–epair skip**: All three functions (`evalSampleBaseAtoms`, `evalSampleCorrectionPhi`, `evalExampleDerivs_*_SR`) must consistently skip epair–epair pairs.
- **DOF state isolation**: Relaxation uses a temporary filtered DOF file; always restore the linear-fit DOF file in a `finally` block.
- **Weighted error display**: `Σ weighted |error|` must always be visible in the GUI for comparing optimization paths.
