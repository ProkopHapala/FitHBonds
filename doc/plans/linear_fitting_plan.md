# Linear Fitting Plan — FitREQ

## Overview

Add a **linear least-squares correction fit** beside the existing nonlinear optimizer. The first implementation keeps RESP-derived atom charges, atom radii, baseline Morse parameters, and all electrostatics fixed. Electrostatics is evaluated **only on atoms**, never on added electron-pair particles; epairs supply finite-support short-range corrections only. The main target is therefore a linear epair correction on top of a fixed atom-only Morse+Coulomb baseline. Atom-pair correction terms (such as Hb-like repulsive/attractive corrections) are optional secondary work. The normal equations (A^T W A, A^T W b) are accumulated directly in C++ — **no design matrix is ever materialized in memory**. Python only solves the small linear system.

---

## Architecture

```
┌──────────────── C++ (hot loop) ────────────────┐    ┌── Python (cold) ──┐
│                                                 │    │                   │
│  for each sample:                               │    │  ATWA += λI       │
│    fillTempArrays()          ← reuse existing   │    │  ATWb += λx0      │
│    Ebase = atom-only Morse+Coulomb               │    │  x = solve(ATWA,  │
│    for each epair–atom pair:                     │──▶ │           ATWb)   │
│      Basis::evalEpair(r,...) ← template arg     │    │                   │
│    b = Eref - EbaseAtoms                         │    │  optional          │
│    accumulate phi ⊗ phi → ATWA                  │    │  mixing-rule       │
│    accumulate phi * b → ATWb                    │    │  projection        │
│  output: ATWA[npar²], ATWb[npar]               │    │                   │
└─────────────────────────────────────────────────┘    └───────────────────┘
```

### Data flow

1. C++ evaluates the fixed **atom-only** baseline `Ebase` and computes the residual target `b = Eref - Ebase` for each sample.
2. C++ computes the sample correction basis vector `phi[npar]` from finite-support epair–atom interactions, accumulates `ATWA += w * phi ⊗ phi`, `ATWb += w * phi * b`, and `sumWB2 += w * b²`.
3. C++ returns `ATWA` (npar×npar), `ATWb` (npar), `sumWB2`, sample count, and effective weight sum to Python.
4. Python adds a diagonal prior regularizer, checks conditioning, and solves the small system.
5. The first fitted result is a type-pair correction table. Per-type factorization is an explicit later projection/optimization step, not an assumed exact conversion.

### Memory footprint

| Buffer | Size | Memory |
|---|---|---|
| `phi` (per-sample, stack) | npar ~40 | 320 B |
| `ATWA` (output) | npar² ~1600 | 12.8 KB |
| `ATWb` (output) | npar ~40 | 320 B |

No design matrix. No per-sample storage beyond the stack-local `phi`.

---

## C++ Side

### File: `cpp/molecular/FitREQ.h`

#### Inspiration from existing code

- **Template pair loop**: `evalExampleDerivs<Func>()` at `@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2143-2182` — template on a pair function and loops over inter-fragment pairs. `evalSampleCorrectionPhi<Basis>()` follows this shape but writes a streamed correction basis vector instead of energy derivatives.

- **Epair pair loop with host check**: `evalExampleDerivs_MorseQ_SR()` at `@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1796-1899` — identifies epairs with `host[i] >= 0`. Reuse this identification and cross-fragment pair traversal, but intentionally omit its electrostatic contribution for epairs in the new correction loop.

- **`fillTempArrays()`**: at `@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:955-1023` — prepares `apos[]` (positions with epair placement) and `Qs[]` (charges with epair charge transfer). Reused as-is.

- **FireCore PN model**: `evalEnergyDerivs()` at `@/home/prokop/git/FireCore-fitREQH/cpp/common/molecular/FitREQ.h:1231-1410` — uses runtime switches (`ivdW`, `iCoul`, `iHbond`, `iEpairs`) to select potential forms within a single generic pair loop. Factors interactions into common intermediates (`fA`, `fR`, `fH1`, `fH2`, `fR0`). This is the pattern for our Basis structs — except we use compile-time template selection instead of runtime switches.

- **Free function basis**: `funcVar_LJQH2` at `@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2127-2141` — pure function of `(r, R0, E0, Q, H, dEdREQH)`. Our Basis structs follow the same principle but write to `phi[col]` instead of `dEdREQH`.

- **Outer sample loop**: `evalSamples_noOmp()` at `@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1241-1268` (FitHBonds version) / `@/home/prokop/git/FireCore-fitREQH/cpp/common/molecular/FitREQ.h:1655-1676` (FireCore version) — loops over samples, calls `evalSampleError()` per sample, accumulates. Our `buildNormalEqs<Basis>()` follows this pattern.

- **`acumDerivs()`**: at `@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1361-1382` — maps per-atom derivatives to per-DOF via `typToREQ[t]`. `pairFits[ti*ntype+tj]` is the analogous mapping from a type-pair to a correction-column block.

- **Finite-range helper patterns**: `smoothstep_down()` and `R4blob()` are mirrored in `@/home/prokop/git/FitHBonds/tests/tFitREQ/basis_functions.py:10-37`. C++ epair basis functors must use equivalent finite-support functions; damped Coulomb is intentionally outside this new correction basis.

- **`getSR2()`**: at `@/home/prokop/git/FireCore-fitREQH/cpp/common/molecular/FitREQ.h:262-269` — Gaussian epair function `H * exp(-(r/w)²)` with derivatives. Our `Basis::evalEpair()` wraps this.

#### New members to add to `FitREQ` class

```cpp
// --- Type-pair → correction-column mapping for linear fitting ---
struct PairFit{
    int atomCol  = -1;  // optional atom–atom correction block
    int epairCol = -1;  // epair–atom short-range correction block
    int atomMask = 0;   // selected atom correction functions
    int epairMask = 0;  // selected epair correction functions
};
std::vector<PairFit> pairFits;  // [ntype*ntype], symmetric descriptors
int nPairCols = 0;              // total enabled correction coefficients
```

`atomCol` and `epairCol` must remain distinct. A single `pairColMap` offset is insufficient because a type-pair may have both an atom correction and an epair correction block.

#### New code to add (after existing eval functions, before OPTIMIZE section)

**1. Basis structs** (near `funcVar_LJQH2` at line 2127):

```cpp
// ── Basis functors for linear correction fitting ──
// The atom-only Morse+Coulomb model is a fixed baseline, not a fit basis.
// Epair functions have finite support and are the phase-one fit basis.
// Each basis provides static nAtom/nEpair and only writes enabled correction terms.

struct Basis_EpairR4blobLorentz {
    static constexpr int nAtom  = 0;
    static constexpr int nEpair = 2;  // R4blob, R4blob*Lorentz
    double rc;
    Basis_EpairR4blobLorentz(double rc_) : rc(rc_) {}
    inline void evalEpair(double r, double w, double* phi, int col) const {
        const double u = r / rc;
        if(u >= 1.0) return;
        const double f = 1.0 - u*u;
        const double fc = f*f;
        phi[col    ] += fc;
        phi[col + 1] += fc / (w*w + r*r);
    }
};

struct Basis_EpairSmoothstep {
    static constexpr int nAtom  = 0;
    static constexpr int nEpair = 2;  // fc, fc²
    double rc;
    Basis_EpairSmoothstep(double rc_) : rc(rc_) {}
    inline void evalEpair(double r, double w, double* phi, int col) const {
        const double fc = smoothstep_down(r, 0.0, rc);
        phi[col    ] += fc;
        phi[col + 1] += fc*fc;
    }
};

// Optional later atom correction. With fixed R, alpha, E0 and charges, the
// Hb-like correction has a linear coefficient multiplying this fixed shape.
struct Basis_AtomHbCorrection {
    static constexpr int nAtom  = 1;  // E0*exp(-2*alpha*(r-R0))
    static constexpr int nEpair = 0;
    double alpha;
    Basis_AtomHbCorrection(double alpha_) : alpha(alpha_) {}
    inline void evalAtom(double r, double R0, double E0, double* phi, int col) const {
        const double e = exp(-alpha*(r-R0));
        phi[col] += E0*e*e;
    }
};
```

The absence of a Coulomb term from `evalEpair()` is intentional: electron pairs do not enter the electrostatic kernel. The fixed atom-only baseline retains the existing atom Coulomb interaction.

**2. Per-sample basis vector** (template, mirrors `evalExampleDerivs_MorseQ_SR`):

```cpp
template <typename Basis>
void evalSampleCorrectionPhi(int isamp, const Basis& basis, double* phi, int npar) const {
    Atoms* atoms = samples[isamp];
    const AddedData* adata = (const AddedData*)atoms->userData;
    for(int k=0; k<npar; k++) phi[k] = 0.0;
    alignas(32) Vec3d apos[atoms->natoms];
    alignas(32) double Qs[atoms->natoms];
    fillTempArrays(atoms, apos, Qs);  // positions only matter in phase-one epair correction
    const int j0 = 0, nj = atoms->n0;
    const int i0 = atoms->n0, ni = atoms->natoms - atoms->n0;
    for(int ii=0; ii<ni; ii++){
        const int i = i0 + ii;
        const bool bEpi = adata->host[i] >= 0;
        const int ti = atoms->atypes[i];
        for(int jj=0; jj<nj; jj++){
            const int j = j0 + jj;
            const bool bEpj = adata->host[j] >= 0;
            if(bEpi == bEpj) continue;  // phase one: epair–atom terms only
            const int tj = atoms->atypes[j];
            const PairFit& fit = pairFits[ti*ntype + tj];
            if(fit.epairCol < 0) continue;
            const int iep = bEpi ? i : j;
            const int te  = bEpi ? ti : tj;
            const double r = (apos[j] - apos[i]).norm();
            basis.evalEpair(r, typeREQs[te].x, phi, fit.epairCol);
        }
    }
}
```

`evalSampleBaseAtoms()` is a separate non-template helper. It evaluates only cross-fragment pairs where neither endpoint is an epair, using fixed atom charges and the fixed baseline Morse+Coulomb parameters. It must not call the present epair-inclusive model evaluators.

**3. Normal equations accumulation** (template, mirrors `evalSamples_noOmp`):

```cpp
void accumNormalEqs(int npar, const double* phi, double b, double w, double* ATWA, double* ATWb, double& sumWB2){
    sumWB2 += w*b*b;
    for(int p=0; p<npar; p++){
        const double wp = w*phi[p];
        ATWb[p] += wp*b;
        for(int q=0; q<=p; q++) ATWA[p*npar + q] += wp*phi[q];
    }
}

template <typename Basis>
void buildNormalEqs(double* ATWA, double* ATWb, double& sumWB2, const Basis& basis){
    const int npar = nPairCols;
    for(int i=0; i<npar*npar; i++) ATWA[i] = 0.0;
    for(int i=0; i<npar; i++) ATWb[i] = 0.0;
    sumWB2 = 0.0;
    std::vector<double> phi(npar);
    for(int isamp=0; isamp<samples.size(); isamp++){
        const double w = weights ? weights[isamp] : 1.0;
        if(!(w >= 0.0) || !std::isfinite(w)) continue;
        evalSampleCorrectionPhi(isamp, basis, phi.data(), npar);
        const double b = samples[isamp]->Energy - evalSampleBaseAtoms(isamp);
        accumNormalEqs(npar, phi.data(), b, w, ATWA, ATWb, sumWB2);
    }
    for(int p=0; p<npar; p++) for(int q=0; q<p; q++) ATWA[q*npar + p] = ATWA[p*npar + q];
}
```

The first implementation is serial. OpenMP is deferred; its eventual implementation uses one thread-local normal-equation accumulator per worker and a final reduction, never shared writes or atomics.

**4. Epair convenience wrapper** (called from the C binding):

```cpp
void buildNormalEqs_EpairR4blobLorentz(double* ATWA, double* ATWb, double& sumWB2){
    buildNormalEqs(ATWA, ATWb, sumWB2, Basis_EpairR4blobLorentz(epairCutoff));
}
```

**5. Pair descriptor construction**:

`buildPairFitsFromCurrentSelection(nEpairBasis)` initializes `pairFits` from the existing FitREQ type/parameter selection rather than a new input file. For every selected epair–atom type pair it assigns a unique `epairCol`, mirrors the descriptor to `[tj*ntype + ti]`, and advances `nPairCols` by `nEpairBasis`. Unselected pairs retain `epairCol = -1`.

This preserves the current selection workflow. A user-facing pair-fit configuration is deferred until the existing mapping has been verified for the linear correction path.

### File: `cpp/libs/FitREQ_lib.cpp`

#### Inspiration from existing code

- **C binding pattern**: `getEs()` at `@/home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:182-208` — wraps `W.evalSamples_omp()` / `W.evalSamples_noOmp()`, passes `Es` and `Fs` arrays. Our `buildNormalEqs()` binding follows the same pattern.

- **Buffer registration**: `init_buffers()` at `@/home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:252-280` — registers C++ arrays for Python access via `getBuff()`. Later, expose read-only correction metadata only if the GUI needs to label columns.

#### New C bindings to add (in `extern "C"` block):

```cpp
// C++ owns nPairCols and verifies output buffer sizes at the binding boundary.
// int getNPairCols()
int getNPairCols(){ return W.nPairCols; }

// double buildNormalEqs_EpairR4blobLorentz(int npar, double* ATWA, double* ATWb)
// Return sumWB2; npar must equal W.nPairCols or the binding fails loudly.
double buildNormalEqs_EpairR4blobLorentz(int npar, double* ATWA, double* ATWb){
    if(npar != W.nPairCols){ printf("ERROR buildNormalEqs: npar=%i expected=%i\n", npar, W.nPairCols); abort(); }
    double sumWB2;
    W.buildNormalEqs_EpairR4blobLorentz(ATWA, ATWb, sumWB2);
    return sumWB2;
}
```

---

## Python Side

### File: `pyBall/FitREQ.py`

#### Inspiration from existing code

- **Binding pattern**: `getEs()` at `@/home/prokop/git/FitHBonds/pyBall/FitREQ.py:116-126` — `lib.getEs.argtypes = [c_double_p, c_double_p, c_bool, c_bool, c_char_p]`, wraps with `_np_as()`. Our `buildNormalEqs()` binding follows identically.

- **Buffer access**: `getBuff()` at `@/home/prokop/git/FitHBonds/pyBall/FitREQ.py:248-258` — `np.ctypeslib.as_array(ptr, shape=sh)`. Used for accessing C++ arrays.

#### New Python bindings to add:

```python
lib.getNPairCols.argtypes = []
lib.getNPairCols.restype = c_int

lib.buildNormalEqs_EpairR4blobLorentz.argtypes = [c_int, c_double_p, c_double_p]
lib.buildNormalEqs_EpairR4blobLorentz.restype = c_double

def buildNormalEqs_EpairR4blobLorentz():
    npar = lib.getNPairCols()
    ATWA = np.zeros((npar, npar))
    ATWb = np.zeros(npar)
    sumWB2 = lib.buildNormalEqs_EpairR4blobLorentz(npar, _np_as(ATWA, c_double_p), _np_as(ATWb, c_double_p))
    return ATWA, ATWb, sumWB2
```

### File: `tests/tFitREQ/basis_functions.py`

Already implemented at `@/home/prokop/git/FitHBonds/tests/tFitREQ/basis_functions.py:1-97`. Contains:
- `morse_repulsive(r, alpha)`, `morse_attractive(r, alpha)` — atom basis
- `damp_coulomb(r, y1, y2, rc)` — damped Coulomb
- `epair_gauss(r, w)`, `epair_r4blob_lorentz(r, rc, w)` — epair basis
- `R4blob(r, rc)`, `lorentzian(r, w)` — building blocks

These are the Python-side reference implementations matching the C++ Basis structs. Used for plotting and verification.

### File: `tests/tFitREQ/basis_plot_widgets.py`

Already implemented at `@/home/prokop/git/FitHBonds/tests/tFitREQ/basis_plot_widgets.py:1-174`. Contains `BasisPlotWidget` — PyQtGraph widget with tabs for atom and epair basis function preview. Can be embedded in the GUI.

### New file: `tests/tFitREQ/linear_fit.py`

Python-side linear solve and post-processing:

```python
import numpy as np

def linear_solve(ATWA, ATWb, lam_diag, x0=None):
    """Solve a diagonally regularized correction fit and fail on invalid shapes."""
    assert ATWA.ndim == 2 and ATWA.shape[0] == ATWA.shape[1]
    assert ATWb.shape == (ATWA.shape[0],)
    lam_diag = np.asarray(lam_diag, dtype=float)
    assert lam_diag.shape == ATWb.shape
    assert np.all(lam_diag >= 0.0)
    rhs = ATWb.copy() if x0 is None else ATWb + lam_diag*np.asarray(x0, dtype=float)
    H = 0.5*(ATWA + ATWA.T) + np.diag(lam_diag)
    eig = np.linalg.eigvalsh(H)
    assert eig[0] > 0.0, f"normal equations are not positive definite: min eigenvalue={eig[0]:.3e}"
    return np.linalg.solve(H, rhs), eig

def weighted_rss(x, ATWA, ATWb, sumWB2):
    return x @ ATWA @ x - 2.0*(x @ ATWb) + sumWB2

def factorize_positive_pairs_log(pair_values, pair_weights, ntype):
    """Later-stage weighted fit: log(h_ij) ≈ u_i + u_j, h_i=exp(u_i)."""
    # Assemble and solve the weighted linear system over only positive fitted pairs.
    # Use its result only as a mixing-rule projection/initialization.
```

Nonnegative fitting is optional and should be added only after selecting a solver consistent with the project dependency policy. The unconstrained solve plus diagnostics is the initial path.

### Fitting modes

**Phase one — epair correction only**

```python
ATWA, ATWb, sumWB2 = fit.buildNormalEqs_EpairR4blobLorentz()
lam_diag = make_epair_prior(ATWA)  # chosen per correction basis column
x, eig = linear_solve(ATWA, ATWb, lam_diag)
rss = weighted_rss(x, ATWA, ATWb, sumWB2)
```

C++ computes `Eref - EbaseAtoms` internally in the same streamed pass; no full `evalSample()` call and no Python-side residual matrix is used.

**Later — atom Hb correction**: extend `PairFit.atomCol` and include an optional fixed-shape atom correction basis alongside the epair blocks. The baseline remains fixed.

---

## Type-Pair Column Mapping

### What it is

`pairFits[ti * ntype + tj]` maps a type-pair to a symmetric `PairFit` descriptor. `epairCol` identifies the finite-range epair correction block; optional future `atomCol` identifies a separate atom-correction block. A negative offset means that correction is not selected.

### How it's built

The first implementation derives selected type pairs from the existing FitREQ selection/mapping rather than discovering all pairs or adding a new configuration file. This preserves the current parameter-selection workflow.

Later, if the existing selection cannot distinguish the desired epair–atom correction pairs, add a minimal extension to that same selection format rather than a parallel map. Each entry must independently enable the atom and epair blocks because their coefficients and physics differ.

### Transferability

All instances of a selected epair type and atom type share the same correction coefficients. The correction loop always writes to the corresponding `PairFit.epairCol`, regardless of atom instance. This is type-pair transferability; atom-wise mixing-rule transferability is the later factorization stage.

### Mixing-rule factorization (later stage)

The initial linear fit deliberately permits an independent correction coefficient vector per selected type-pair. This measures the maximum correction flexibility and identifies whether the selected basis is adequate. It is **not** assumed to be exactly representable by atom-wise parameters.

For an Hb-like positive pair correction `h_ij`, use the following staged workflow:

1. **Unconstrained diagnostic fit**: fit `h_ij` independently with nonnegative bounds or an active-set NNLS solver. Inspect the pair table and held-out error.
2. **Rank-1 projection in log space**: for positive fitted entries, solve the weighted linear system
   \[
   \log h_{ij} \approx u_i + u_j, \qquad h_i=\exp(u_i).
   \]
   This is preferable to a raw SVD because it enforces positivity and directly expresses the desired mixing rule `h_ij = h_i h_j`. Missing pair entries are simply omitted from the weighted equations.
3. **Constrained refinement**: use the projected `h_i` as initialization for a small nonlinear least-squares / Gauss–Newton or coordinate-descent refinement of the original sample energy. Holding all type amplitudes except one fixed makes that coordinate linear; impose `h_i >= 0`.
4. **Accept or reject projection**: compare the pair-table RSS against the factored-model RSS. The gap quantifies the cost of transferability. Do not hide it by averaging incompatible values.

For ordinary Morse mixing, keep `R_i` and baseline `E_i` fixed in phase one. Lorentz–Berthelot structure is already retained by the baseline (`R_ij = R_i + R_j`, `E_ij = E_iE_j` in the current representation). Any later fit of positive pair amplitudes can use the same log-space projection or serve as initialization for constrained atom-wise refinement.

Charges are intentionally excluded from this factorization phase: atom and epair charges remain fixed from RESP, and epairs never contribute to electrostatics.

---

## Implementation Order

### Phase 1: Core C++ — epair correction only

1. **Add `PairFit` descriptors** to `FitREQ.h`. Build them from the existing type/parameter selection; do not introduce a new user-facing pair-selection format in phase one.
2. **Add `evalSampleBaseAtoms()`**: fixed atom-only Morse+Coulomb cross-fragment energy. It must skip every epair and not add epairs to electrostatics.
3. **Add finite-support epair Basis structs** next to `funcVar_LJQH2`.
4. **Add `evalSampleCorrectionPhi<Basis>()`** template function for epair–atom pairs only.
5. **Add `accumNormalEqs()`** and serial `buildNormalEqs<Basis>()`, returning `ATWA`, `ATWb`, `sumWB2`, sample count, and weight sum.
6. **Write C++ parity tests** before bindings: direct correction energy `phi·x`, mapping, and streamed normal-equation agreement with a tiny explicit test matrix.

### Phase 2: C and Python interfaces

7. **Add C bindings** in `FitREQ_lib.cpp` for map construction, `nPairCols`, and streamed epair normal equations. C++ owns the coefficient count; Python cannot supply an unchecked `npar`.
8. **Add Python wrappers** in `pyBall/FitREQ.py`, following `getEs()`.
9. **Create `tests/tFitREQ/linear_fit.py`** with diagonal-prior solve, conditioning diagnostics, RSS evaluation from `sumWB2`, and an optional nonnegative solve.

### Phase 3: GUI integration

10. **Add a linear epair-fit action** to the GUI: calculate streamed normal equations, solve, display coefficient table, train RSS, and conditioning diagnostics.
11. **Embed `BasisPlotWidget`** from `@/home/prokop/git/FitHBonds/tests/tFitREQ/basis_plot_widgets.py` for finite-support basis preview.

### Phase 4: Model expansion and transferability

12. **Add optional atom Hb correction basis** on the fixed Morse baseline.
13. **Run independent pair-table fits** to assess ultimate flexibility.
14. **Add log-space positive factorization and constrained refinement** to quantify/enforce atom-wise mixing rules.
15. **Defer OpenMP** until serial results and tests are correct; then add deterministic thread-local reductions.

---

## Key Caveats

- **Fixed atom baseline**: `R`, `E`, atom charges, and baseline Morse/Coulomb are fixed from existing parameters and RESP-derived charges in phase one. A linear epair fit changes only the correction coefficients.
- **No epair electrostatics**: epairs are deliberately absent from the Coulomb/Ewald kernel for performance and parity with the existing force field. The new correction basis is finite-range short-range only.
- **No fitted charge transfer**: `fillTempArrays()` currently transfers epair charge from its host at `@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1000-1003`. Charge fitting is excluded because variable host/epair charges make Coulomb products nonlinear. If epairs are present structurally, their positions can still be used for the SR correction; their charges are irrelevant to phase-one `phi`.
- **Epair-epair skip**: phase one includes epair–atom corrections only; `if(bEpi == bEpj) continue` intentionally skips atom–atom and epair–epair terms in the correction loop.
- **Finite support is required**: every epair basis must vanish at and beyond its cutoff (`R4blob`, smoothstep, or equivalent). The cutoff is a fixed basis hyperparameter during each linear solve.
- **Inter-fragment only**: loop `i0=atoms->n0, ni=atoms->natoms-atoms->n0` over `j0=0, nj=atoms->n0` ensures only cross-fragment pairs contribute, as in `@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1820-1821`.
- **Normal-equation conditioning**: direct `A^TWA` accumulation meets the memory goal but squares the design condition number. Use column-aware diagonal priors and report rank/conditioning; do not mask singularity with an arbitrary scalar λ.

---

## File Summary

| File | Role | Status |
|---|---|---|
| `cpp/molecular/FitREQ.h` | `PairFit`, fixed atom baseline, finite-range epair Basis structs, `evalSampleCorrectionPhi<Basis>`, streamed normal equations | **Done** |
| `cpp/libs/FitREQ_lib.cpp` | C bindings for `getNPairCols`, `buildNormalEqs_EpairR4blobLorentz`, `evalSampleCorrectionPhi_EpairR4blobLorentz`, `evalSampleBaseAtoms` | **Done** |
| `pyBall/FitREQ.py` | Python ctypes wrappers for all new C functions | **Done** |
| `tests/tFitREQ/basis_functions.py` | Python reference basis functions (for plotting/verification) | **Done** `@/home/prokop/git/FitHBonds/tests/tFitREQ/basis_functions.py:1-97` |
| `tests/tFitREQ/basis_plot_widgets.py` | PyQtGraph basis preview widget | **Done** `@/home/prokop/git/FitHBonds/tests/tFitREQ/basis_plot_widgets.py:1-174` |
| `tests/tFitREQ/linear_fit.py` | diagonal-prior `linear_solve()`, RSS diagnostics, NNLS, conditioning report | **Done** |
| `tests/tFitREQ/test_linear_epair_headless.py` | Headless parity test: streamed vs explicit normal equations | **Done** |
| `tests/tFitREQ/plot_basis_functions.py` | Standalone basis plot script | **Done** |
| `data/AtomTypes.dat` | Source of fixed R, H values per type | **Existing** |
