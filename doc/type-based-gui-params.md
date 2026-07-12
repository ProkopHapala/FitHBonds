---
type: TopicalAudit
title: Type-Based GUI Parameter Editing
tags: [topic, gui, fitting, cross-language]
---

## Summary

The FitHBonds GUI now exposes per-atom-type parameters (R, E, Q, H) directly in spin boxes,
read from the types actually present in the loaded samples. This replaces the previous
DOF-file-based mapping which connected to subtypes (E_HO, E_O3) that didn't match the base
types (E, E_h) assigned to atoms during epair construction. The GUI writes directly to the
C++ `typeREQs` array and calls `getEs(bDOFtoTypes=False)`, bypassing the DOF→type mapping
entirely for interactive parameter exploration.

## Implementations

| Language | Location | Status | Notes |
|----------|----------|--------|-------|
| C++ | `cpp/libs/FitREQ_lib.cpp` | active | Added `getTypesPresent()` wrapper; exposes `typesPresent` in `init_buffers` |
| C++ | `cpp/molecular/FitREQ.h` | active | `countTypesPresent()` already existed; `typesPresent` vector populated by `loadXYZ` |
| Python | `pyBall/FitREQ.py` | active | Added `getTypesPresent()` wrapper returning numpy array |
| Python | `tests/tFitREQ/fitreq_backend.py` | active | `get_present_types()` method; `evaluate()` writes `typeREQs` directly with `bDOFtoTypes=False` |
| Python | `tests/tFitREQ/gui_fitreq_pg.py` | active | `_init_dof_spins()` builds 4 spin boxes (R,E,Q,H) per present type; `do_evaluate_and_plot()` collects and passes them |

## Key Design Decisions

- **Direct `typeREQs` writes**: The GUI writes to the ctypes numpy view of `typeREQs`,
  which is the same memory as the C++ `Quat4d* typeREQs` array. No copy or sync needed.
- **`bDOFtoTypes=False`**: Since we write `typeREQs` directly, we skip `DOFsToTypes()`
  in `getEs`. This prevents the DOF-based mapping from overwriting our values.
- **Types from samples, not DOF file**: `countTypesPresent()` scans all sample atoms
  and counts per-type occurrences. The GUI shows only types with count > 0.
- **4 parameters per type**: R (vdW radius), E (vdW well depth), Q (charge), H (H-bond
  correction). These are the 4 components of `Quat4d typeREQs[ityp]`.

## Root Cause of Previous Bug

The DOF file (`dofSelection_H2O_MorseSR.dat`) mapped DOFs to types `E_HO` (ityp=4) and
`E_O3` (ityp=6). However, `buildBondsAndEpairs` → `addEpair` assigns epair types using
`params->atypes[ityp].ePairType`, which resolves to base types `E` (ityp=1) and `E_h`
(ityp=3). So `DOFsToTypes()` updated `typeREQs[4]` and `typeREQs[6]`, but `evalSample`
read `typeREQs[1]` and `typeREQs[3]` — completely different memory.

## Open Issues

- **Relaxation**: `run_relax()` is disabled (shows TODO message). The DOF-based optimizer
  needs adaptation to work with type-based parameters.
- **H parameter initialization**: `typeREQs[ityp].w` (H) starts at 0.0, not from
  `params->atypes[ityp].Hb`. The Hb value from `AtomTypes.dat` is used by the builder
  for epair placement geometry, but not copied to `typeREQs.w`.
- **Save/Load format**: Changed from DOF file format to simple `ityp name R E Q H` text.
- **Ignore Hb checkbox**: Still present in GUI but no longer wired to `evaluate()`.

## Files Changed

### Modified (tracked)
- `cpp/libs/FitREQ_lib.cpp` — `getTypesPresent()` wrapper; `typesPresent` in `init_buffers`
- `cpp/molecular/FitREQ.h` — `getSampleLayout`, `updateAllEpairPositions`, `getAtomTypeName`, `apos_persist` (from earlier session)
- `pyBall/FitREQ.py` — `getTypesPresent()` wrapper; `apos_persist`/`natoms_max` buffer registration
- `tests/tFitREQ/fitreq_backend.py` — `get_present_types()`, new `evaluate()` signature, `types_present` tracking
- `tests/tFitREQ/gui_fitreq_pg.py` — Per-type R/E/Q/H spin boxes, direct `typeREQs` writes, updated save/load

### Untracked (new)
- `run_gui.sh` — Build + launch script
- `tests/tFitREQ/test_eval.py` — Test evaluate with DOF values
- `tests/tFitREQ/test_eval2.py` — Test energy map changes with DOFs
- `tests/tFitREQ/test_eval3.py` — Test typeREQs updates after getEs
- `tests/tFitREQ/test_type_params.py` — Test type-based parameter evaluation
- `tests/tFitREQ/test_dof_E.dat` — Test DOF file for E-type parameters
- `doc/chats/SteamlineGUIupdate.chat.md` — Chat log
