# USER

to clarify
1) I do not see why we should call exportSampleToXYZ  every time we cahnge some param. We should NEVER call exportSampleToXYZ  unless ser explictly click export, also we should never reload anything from disk when we change wiggets params. From you description I have impression that the whole system is stupid redudntant crap which reinitialize everything every change! that is horendously inefficient and we strive fro fast interactive feedback! we should do minimum amount of work - just modify the params in C++ via the ctypes interface (we have the access to internal C++ buffers from python, right?) and recauclate the energies of the samples, not do any unnecesary reinitialization upload/download of the whole thing. 
2) Lepairs and typeREQs is something else, indepdnented, we should set global Lepairs but still we should update the params from wiggets, is that clear?

Because I see theare are serous deep architectureal problem lets not program yet, (I do not want any chakcing crappy solution), lets discuss the whole architectorue ad plan serious refactor

---

# GLM 5.2

You're right, the current architecture is fundamentally broken for interactive use. Let me lay out the problems and a proposed clean design for discussion.

## Current Architecture (broken)

```
User changes DOF spin
  → trigger_update()
    → do_evaluate_and_plot()
      → session.evaluate()
        → fit.setGlobalParams(kMorse, Lepairs)     # OK — ctypes call
        → fit.DOFs[:nDOFs] = dof_values             # OK — direct buffer write
        → fit.getEs(bDOFtoTypes=True)               # OK — calls DOFsToTypes + evalSamples
      → _update_atom_overlay()
        → parse_first_fragment()
          → fit.exportSampleToXYZ(0, '/tmp/...')    # WRONG — writes to DISK
          → open('/tmp/...') and parse it           # WRONG — reads from DISK
        → recompute epair positions in Python       # OK-ish but uses stale data
```

**Problems:**
- [exportSampleToXYZ](cci:1://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:186:0-192:1) writes to disk on **every param change** (called 3x per update, once per plot panel)
- [parse_first_fragment](cci:1://file:///home/prokop/git/FitHBonds/tests/tFitREQ/fitreq_backend.py:159:0-186:16) reads that file back from disk
- The exported positions are **initial** `atoms->apos`, not the `Lepairs`/`H`-adjusted positions from [fillTempArrays](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:959:0-1027:1) (those are temporary, computed during [evalSample](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1167:0-1226:1))
- Even with caching, we're doing disk I/O on system load that shouldn't be needed
- `bEpairDistByType` and `Lepairs` are conflated — they're independent controls

## What we have from Python via ctypes

From [fit.getBuffs()](cci:1://file:///home/prokop/git/FitHBonds/pyBall/FitREQ.py:300:0-330:28):
- `fit.DOFs` — numpy view of C++ `DOFs[nDOFs]` — **writable** (we already write to it)
- `fit.typeREQs` — numpy view of C++ `typeREQs[ntype]` (but shaped as 1D `(ntype,)` — actually `(ntype*4,)` reshaped)
- `fit.nbatch`, `fit.nDOFs`, `fit.ntype`, `fit.n0`, `fit.n1` — dimensions
- [fit.setGlobalParams(kMorse, Lepairs)](cci:1://file:///home/prokop/git/FitHBonds/pyBall/FitREQ.py:74:0-75:47) — sets global params
- [fit.getEs(bDOFtoTypes=True)](cci:1://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:213:0-239:1) — evaluates energies (calls [DOFsToTypes](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:905:0-912:1) internally)

**What we DON'T have:**
- Direct access to `atoms->apos` (atom positions per sample) — these are inside `samples[isamp]` in C++ `std::vector`, not exposed as a flat buffer
- Direct access to `ad->host` (host atom indices for epairs)
- Direct access to `ad->dirs` (direction vectors for epairs)

## Proposed Clean Architecture

### Phase 1: System Load (cold path — once per system)

```
load_selected_system()
  → fit.clearSamples()
  → fit.loadDOFSelection(dof_file)
  → fit.loadXYZ(xyz_path, bAddEpairs=True)
  → fit.getBuffs()
  → parse_xyz_to_grid(ref_xyz_path)  → Gref, angles, distances, seq
  → get_atom_layout()  → core positions, host indices, epair direction vectors
  → _init_dof_spins()  → create widgets from dof_data
```

For `get_atom_layout()`, two options:

- **Option A**: Add a C++ function `getSampleLayout(int isamp, double* pos, int* host, int* atypes, int natoms)` that copies `atoms->apos`, `ad->host`, `atoms->atypes` into provided buffers. No disk I/O, pure memory copy. This is the **right** solution.

- **Option B**: Call [exportSampleToXYZ](cci:1://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:186:0-192:1) **once** on load, parse the file, cache positions + host indices + compute direction vectors. Still uses disk I/O but only once. Works with current C++ code, no C++ changes needed.

Either way, after load we cache:
- `core_pos[n_core, 3]` — static core atom positions
- `epair_host[n_epair]` — index into core_pos for each epair's host
- `epair_dir[n_epair, 3]` — **normalized** direction vector from host to epair (computed once from initial positions)
- `epair_typename[n_epair]` — type name for looking up H DOF

### Phase 2: Param Change (hot path — every widget change)

```
DOF spin valueChanged
  → trigger_update()
    → fit.DOFs[:nDOFs] = dof_values          # direct buffer write, no reinit
    → fit.setGlobalParams(kMorse, Lepairs)   # only if kMorse/Lepairs changed
    → _, Es, _ = fit.getEs(bDOFtoTypes=True) # evaluate energies
    → Gm[seq[:,0], seq[:,1]] = Es[:nmap]     # map to grid
    → update plot image                      # just the heatmap
    → recompute epair positions:             # pure Python, no C++ call
        for each epair i:
          H = epair_h_by_type[typename[i]]   # from DOF spin (comp 3)
          pos[i] = core_pos[host[i]] + epair_dir[i] * H
    → update atom overlay scatter            # just scatter dots
```

**No disk I/O. No file parsing. No reinitialization. No reload.** Just:
1. Write DOFs to C++ buffer (numpy slice assignment)
2. Call [getEs](cci:1://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:213:0-239:1) (energy evaluation only)
3. Map energies to grid (fancy indexing)
4. Recompute epair positions in Python (simple vector math)
5. Update plot

### Key Design Points

1. **`Lepairs` vs `typeREQs[ityp].w` (H)**: These are independent. `Lepairs` is a global fallback. When `bEpairDistByType=true`, the H parameter (comp 3) of each epair's atom type overrides `Lepairs` for that type. Both should be settable from the GUI. The `spin_Lepairs` widget sets the global; the H DOF spin sets per-type.

2. **`bEpairDistByType`**: Should be `true` when the DOF file contains H (comp 3) entries for epair types, `false` otherwise. Or just always `true` — if no H DOF exists for a type, it falls back to the initial value from `AtomTypes.dat`.

3. **DOF → typeREQs mapping**: [getEs(bDOFtoTypes=True)](cci:1://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:213:0-239:1) already calls [DOFsToTypes()](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:905:0-912:1) which copies DOF values into `typeREQs`. So writing to `fit.DOFs` and calling [getEs](cci:1://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:213:0-239:1) is sufficient — no need to manually update `typeREQs`.

4. **Atom overlay**: Core atoms never move. Only epair positions change, and only based on H/Lepairs. The direction vectors are static (determined by molecular geometry). So we only need to recompute `epair_pos = host_pos + dir * H` — a few NumPy operations.

5. **What to add to C++ (Option A)**: A single function `getSampleLayout` that copies atom positions, host indices, and atom types into Python-provided buffers. ~15 lines of C++. Eliminates all disk I/O from the hot path and the cold path.

### Questions for you

1. **Option A or B for atom layout?** A is cleaner (no disk I/O at all) but requires a small C++ addition. B works with current C++ but uses disk I/O once on load.

2. **`bEpairDistByType`**: Always on? Or toggle based on whether H DOFs are present in the DOF file?

3. **Should `spin_Lepairs` still affect epair positions when `bEpairDistByType=true`?** In C++, when `bEpairDistByType=true`, `Lepairs` is completely ignored for epair positioning. Should the GUI reflect this (disable `spin_Lepairs` for epair positioning), or should `Lepairs` serve as a fallback for types without an H DOF?

---

# USER

1) I definitely pro C++ cnahges, C++ is there to be changed, it is not some obscure 3rd party library, I consider python as just thin inferface to C++, majority of work should be done in C++
2) getSampleLayout is nice and gneral we should make it. But I'm thinking it can be also better to make specialized C++ function to do the geometry change (set Lpairs) for all samples direcly in C++ to minimize python overhed (just one function call from python) or to do it for range of samples in one call. We want to minimize python overhead. Also check if there are not alreayd function doing it like set Aux Data or something like this
3) But the proposed changes are not only about geometry (Lepairs), we also need to hange the typeREQ params. We have access to those as buffrs? 

---

# GLM 5.2

Good points. Let me check what's already available.




Now let me check what `typeREQs` actually looks like — is it `Quat4d*` (ntype × 4 doubles)?

Now let me check if there are existing functions that expose atom layout data:

Now let me check what the `typeREQs` buffer shape is in Python — it's registered as `(ntype,)` but it's actually `Quat4d[ntype]` = `double[ntype*4]`:

Here's the full picture:

## Answers to your questions

### 1. C++ changes — agreed

C++ is ours to modify. All the heavy lifting should be there.

### 2. `getSampleLayout` + specialized geometry function

**What already exists in C++ ([AddedData](cci:2://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:91:0-159:1) struct, `@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:92-160`):**
- `atoms->apos[natoms]` — Vec3d positions (in `samples[isamp]`)
- `ad->host[natoms]` — int host index per atom (-1 for core atoms)
- `ad->dirs[nep]` — Vec3d normalized direction vectors for epairs
- `ad->bs[nep]` — Vec2i (host_idx, epair_idx) bonds
- `ad->nep` — number of epairs
- `atoms->atypes[natoms]` — int type index per atom
- `atoms->n0` — number of core atoms in fragment 0

None of these are exposed to Python currently. They're inside `std::vector<Atoms*> samples` in C++.

**Proposed C++ functions:**

```cpp
// Cold path — call once on system load
// Copies layout data for sample isamp into Python-provided buffers
void getSampleLayout(int isamp, int natoms, double* pos, int* host, int* atypes, int* n0, int* nep);

// Hot path — call when Lepairs or H params change
// Recomputes epair positions in C++ for sample isamp using current typeREQs[ityp].w or Lepairs
// Returns the updated positions in the provided buffer
void updateEpairPositions(int isamp, double* pos_out);
```

Or even better — a **batch** version that updates all samples at once:

```cpp
// Hot path — recompute epair positions for ALL samples
// Fills pos_out[n_samples * natoms * 3] with current positions
// (only epair positions change; core atoms are copied as-is)
void updateAllEpairPositions(double* pos_out);
```

But actually, for the GUI we only visualize **sample 0** (the first fragment). So a single-sample version is sufficient. The key insight: [fillTempArrays](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:959:0-1027:1) already does this computation during [evalSample](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1167:0-1226:1), but the results are in a temporary `apos` array that's not persisted. We could either:
- **Option A**: Make [fillTempArrays](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:959:0-1027:1) store results in a persistent buffer we can read
- **Option B**: Add a separate `getEpairPositions` function that just does the geometry math without full energy evaluation

Option B is cleaner — it's a lightweight geometry-only function.

### 3. `typeREQs` buffer access — yes, we have it

From `@/home/prokop/git/FitHBonds/pyBall/FitREQ.py:317`:
```python
typeREQs = getBuff("typeREQs", (ntype,))  # registered as double* 
```

But `typeREQs` is `Quat4d*` in C++ = `double[ntype * 4]`. The Python side gets it as shape `(ntype,)` which is wrong — it should be `(ntype, 4)`. The [evaluate](cci:1://file:///home/prokop/git/FitHBonds/tests/tFitREQ/fitreq_backend.py:298:4-316:17) method already works around this by manually reshaping (`@/home/prokop/git/FitHBonds/tests/tFitREQ/fitreq_backend.py:304-305`).

**The flow is:**
1. Python writes DOF values → `fit.DOFs[:nDOFs] = dof_values` (direct buffer write)
2. [getEs(bDOFtoTypes=True)](cci:1://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:213:0-239:1) calls [DOFsToTypes()](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:905:0-912:1) which copies `DOFs[i]` → `typeREQs[ityp].array[comp]`
3. During [evalSample](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1167:0-1226:1) → [fillTempArrays](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:959:0-1027:1) reads `typeREQs[ityp].w` (H param) for epair distance

So **writing DOFs is sufficient** — [getEs](cci:1://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:213:0-239:1) propagates them to `typeREQs` automatically. We don't need to manually write `typeREQs`.

But there's a subtlety: types **without** a DOF entry won't be updated by [DOFsToTypes](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:905:0-912:1). Their `typeREQs[ityp].w` stays at the initial value from `AtomTypes.dat`. That's correct behavior — `Lepairs` is the global fallback for those types.

## Revised Architecture Proposal

### C++ additions (3 functions):

```cpp
// Cold path: get static layout for sample isamp
// pos[natoms*3], host[natoms], atypes[natoms], dirs[nep*3], bs[nep*2]
void getSampleLayout(int isamp, int natoms, double* pos, int* host, int* atypes, 
                     int nep, double* dirs, int* bs, int* n0_out, int* nep_out);

// Hot path: recompute epair positions for sample isamp
// Uses current typeREQs[ityp].w (if bEpairDistByType) or Lepairs
// Writes only epair positions into pos_out (core atoms unchanged)
// pos_out must be pre-filled with core atom positions
void getEpairPositions(int isamp, double* pos_out);

// Hot path alternative: just return epair positions for sample isamp
// epair_pos[nep*3] — just the epair positions, not all atoms
void getEpairPositionsOnly(int isamp, int nep, double* epair_pos_out);
```

### Python hot path:

```python
def trigger_update(self):
    # 1. Write DOFs to C++ buffer (already have this)
    self.fit.DOFs[:nDOFs] = dof_values
    self.fit.setGlobalParams(kMorse, Lepairs)
    
    # 2. Evaluate energies (calls DOFsToTypes internally)
    _, Es, _ = self.fit.getEs(bDOFtoTypes=True)
    
    # 3. Map to grid (fancy indexing, already vectorized)
    Gm[seq[:,0], seq[:,1]] = Es[:nmap]
    
    # 4. Update heatmap (just image data)
    self.img_model.setImage(Gm.T)
    
    # 5. Get epair positions from C++ (one ctypes call)
    self.fit.getEpairPositionsOnly(0, self.nep, self.epair_pos_buf)
    
    # 6. Update scatter (just dot positions)
    self.scatter.setData(x=xs, y=ys)
```

**Zero disk I/O. Zero file parsing. Zero reinitialization.** The hot path is:
1. Numpy slice assignment (DOFs)
2. One ctypes call (getEs)
3. Numpy fancy indexing (grid mapping)
4. One ctypes call (getEpairPositions)
5. Two pyqtgraph updates (image + scatter)

### Questions:

1. **`getEpairPositionsOnly` vs `getEpairPositions`** — do we need full atom positions or just epair positions? For the overlay we need both core + epair, but core atoms are static. So we could cache core positions and only fetch epair positions on the hot path.

2. **Should `bEpairDistByType` be automatic?** I'd suggest: always `true`. If a type has no H DOF, its `typeREQs[ityp].w` stays at the `AtomTypes.dat` default. `Lepairs` becomes a global override that's only used when `bEpairDistByType=false`. This way both controls work independently — `Lepairs` for global, H DOF for per-type.

3. **The `typeREQs` buffer shape bug** — should we fix [getBuffs()](cci:1://file:///home/prokop/git/FitHBonds/pyBall/FitREQ.py:300:0-330:28) to return `(ntype, 4)` instead of `(ntype,)`? That would make the buffer directly usable without manual reshaping.

---

# USER

you are mistakend serously
"But actually, for the GUI we only visualize sample 0 (the first fragment). So a single-sample version is sufficient. "
NO! definitely not. when we plot the imshow energy profiles we plot the map compised of all angular and radial samples, (hundersts or thousands samples), so definitely it is not enough to update just one. We must update all and recompute it! 

2) definitely we want void updateAllEpairPositions(double* pos_out); not void updateEpairPositions(int isamp, double* pos_out);, maybe as I said we can specify range of samples to update updateAllEpairPositions(double* pos_out, int i0, int i1); 

3) Option A: Make fillTempArrays store results in a persistent buffer we can read, we need to evaluate energy after we change Lepair, but it should be decoupled (separate calls) so yes, it is better to have it persistent


4) yes it should be typeREQs(ntype, 4) esposed as numpy array

5) Not sure I understnad what you ask here
``
Should bEpairDistByType be automatic? I'd suggest: always true. If a type has no H DOF, its typeREQs[ityp].w stays at the AtomTypes.dat default. Lepairs becomes a global override that's only used when bEpairDistByType=false. This way both controls work independently — Lepairs for global, H DOF for per-type.
``
typeREQs[ityp].w is something very different than Lepair, one is radius of the function and amplitude and the other is distance of epair from host



---

# GLM 5.2

You're right, I was confused. Let me correct my understanding:

### Correction on `typeREQs[ityp].w` vs `Lepairs`

I was wrong to conflate them. They are fundamentally different:
- **`Lepairs`** — geometric: distance of epair from host atom (where the epair dot sits in space)
- **`typeREQs[ityp].w` (H)** — potential parameter: controls the shape/amplitude of the epair's basis function (how the epair interacts energetically)

Setting `bEpairDistByType=true` was **wrong** — it abuses the H potential parameter as a geometric distance. We should keep `bEpairDistByType=false` always. `Lepairs` controls geometry, H controls the potential. They are independent.

### Correction on sample count

The energy heatmap is a 2D map of **all** samples (hundreds/thousands — angular × radial scan). [getEs](cci:1://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:213:0-239:1) already evaluates all of them. The atom overlay shows one representative geometry (sample 0). But the epair position computation in [fillTempArrays](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:959:0-1027:1) happens for **every** sample during [evalSample](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1167:0-1226:1). So the persistent buffer needs to store all samples' positions, not just sample 0.

### Revised C++ plan

**1. Persistent `apos` buffer in [fillTempArrays](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:959:0-1027:1)**

Currently [fillTempArrays](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:959:0-1027:1) writes to a local `apos` that's allocated per-call. Make it write to a persistent member buffer `apos_persist[samples.size() * natoms_max]` (or per-sample persistent arrays). After [getEs](cci:1://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:213:0-239:1) runs, Python can read the positions.

Actually — [fillTempArrays](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:959:0-1027:1) is called inside [evalSample](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1167:0-1226:1) which is called inside [getEs](cci:1://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:213:0-239:1). So after [getEs](cci:1://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:213:0-239:1) returns, the positions are already computed. We just need to persist them rather than discarding.

**2. `getSampleLayout` (cold path)**

```cpp
// Copies static layout data for sample isamp into Python buffers
// Core atom positions, host indices, atom types, epair direction vectors
void getSampleLayout(int isamp, int natoms, double* pos, int* host, int* atypes,
                     int nep, double* dirs, int* bs, int* n0_out, int* nep_out);
```

**3. `updateAllEpairPositions` (hot path — or just read persistent buffer)**

Two approaches:
- **Approach A**: After [getEs](cci:1://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:213:0-239:1) runs (which calls [fillTempArrays](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:959:0-1027:1) for all samples), just read the persistent `apos` buffer. No separate C++ call needed — positions are already computed as a side effect of energy evaluation.
- **Approach B**: Separate `updateAllEpairPositions(double* pos_out, int i0, int i1)` that recomputes geometry without energy evaluation. Useful if you want to update the overlay without re-evaluating energies.

Approach A is more efficient — we already pay the cost during [getEs](cci:1://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:213:0-239:1), so just read the results. Approach B adds a separate pass.

I'd suggest **Approach A**: make [fillTempArrays](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:959:0-1027:1) persist `apos` to a member buffer, expose it via [getBuff("apos_persist")](cci:1://file:///home/prokop/git/FitHBonds/pyBall/FitREQ.py:290:0-297:19) or a dedicated function. Then the hot path is:

```
1. fit.DOFs[:nDOFs] = dof_values        # buffer write
2. fit.setGlobalParams(kMorse, Lepairs) # if changed
3. _, Es, _ = fit.getEs(bDOFtoTypes=True) # evaluate all samples (also computes positions)
4. Gm[seq[:,0], seq[:,1]] = Es[:nmap]    # map to grid
5. Read apos_persist for sample 0        # just numpy slice from C++ buffer
6. Update heatmap + scatter             # pyqtgraph
```

**4. Fix `typeREQs` shape to `(ntype, 4)`**

In [getBuffs()](cci:1://file:///home/prokop/git/FitHBonds/pyBall/FitREQ.py:300:0-330:28) change:
```python
typeREQs = getBuff("typeREQs", (ntype, 4))  # was (ntype,)
```

**5. `bEpairDistByType = false` — revert my earlier change**

Remove [setEpairDistByType(1)](cci:1://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:86:0-88:1) from session init. `Lepairs` always controls epair distance. H (comp 3) is purely a potential parameter.

### Summary of C++ changes:

| Function | Path | Purpose |
|---|---|---|
| `getSampleLayout` | Cold | Copy static layout (pos, host, atypes, dirs, bs) for one sample |
| Persist `apos` in [fillTempArrays](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:959:0-1027:1) | Hot (side effect) | After [getEs](cci:1://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:213:0-239:1), positions are available to read |
| Expose `apos_persist` buffer | Hot | Python reads positions via [getBuff](cci:1://file:///home/prokop/git/FitHBonds/pyBall/FitREQ.py:290:0-297:19) or dedicated function |
| Fix `typeREQs` shape | One-time | `(ntype, 4)` instead of `(ntype,)` |

Does this look right? Should I proceed with implementation, or do you want to adjust the plan further?