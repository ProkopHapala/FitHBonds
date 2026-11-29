# Flexible Electron Pairs (Hessian-Aware Fitting) — Design Proposal for Discussion

**Status:** implemented and verified (2026-11-29). C++ core in `cpp/molecular/FitREQ.h` (`getEpairSR` radial derivatives, `AddedData::dpos` displacement state, elastic energy in both evaluators, `evalEpairForcesHessian`, per-epair damped-Newton `relaxEpairs`), C ABI in `cpp/libs/FitREQ_lib.cpp`, Python wrappers in `pyBall/FitREQ.py`. Verification `tests/tFitREQ/test_epair_relax.py` — all pass: force parity 4e-9, Hessian parity 2e-8, consistency identity with δ≠0 9e-10, variational property exact, linear-response limit within 1%, rigid regression unchanged. Stiffness scan `tests/tFitREQ/scan_epair_stiffness.py`, results in `tests/tFitREQ/out_flex/stiffness_consistency_H2O.png` — see §10.

**Status (original):** proposal v2. Self-contained, written for review by another person/AI without access to the code. v2 incorporates a critical review of v1 — corrections are integrated in-place (not marked), so this document should be read as the current best design.
**Repo:** `FitHBonds` (`/home/prokophapala/git/FitHBonds`). Main file: `cpp/molecular/FitREQ.h` (~3300 lines, class `FitREQ`). Python: `pyBall/FitREQ.py` (ctypes), `tests/tFitREQ/fitreq_backend.py`, `tests/tFitREQ/linear_fit.py`, GUI `tests/tFitREQ/gui_fitreq_pg.py`.

> [Implementation review (§9)](#9-implementation-review) supersedes v2 where the sections disagree. Use its scope, solver, state ownership, and verification criteria to implement the feature. The v2 proposal is retained below for context.
>
> [Current experiment (§11)](#11-fixed-coefficient-comparison-of-relaxation-methods) compares energies evaluated at the actual displaced dummy positions from a single Hook-law response and converged Newton relaxation. The rigid geometry supplies the baseline.

---

## 0.0 Motivation and hard constraints (clarified 2026-11-29, read before everything else)

**Why this feature exists — the goal is NOT energy improvement.** In production molecular dynamics the epairs cannot be held rigidly at their anchor positions: rigid attachment would require constraint machinery (SHAKE/RATTLE-like) extended to dummy atoms — costly and complicated, especially since constraint satisfaction for multi-center dummy geometries is a solved problem nobody wants to re-solve. The practical alternative is to attach epairs to their host atoms by **springs of physically realistic stiffness** (of the order of ordinary bonded force-field constants, e.g. UFF: `k∥ ~ 20–30 eV/Å²` radial from bond stretching, `k⊥ ~ 2–5 eV/Å²` transverse from angular bending via `k⊥ ≈ k_ang/L²`). With such springs, MD is stable without any constraints — but **the epairs then genuinely deflect under interaction forces**, so the effective dimer interaction in production MD is the *relaxed* one, not the rigid one. If the SR coefficients are fitted on a rigid-epair model but production MD runs flexible epairs, the interaction curves are systematically inconsistent. **The fitting must therefore be aware of the finite stiffness that will be used in production.** Success is measured by *consistency between the fitted model and the production model*, not by energy lowering of the fit. The stiffness itself is a physical parameter of the model (UFF-like magnitude), not a hyperparameter to be optimized for fit quality; scanning a few values serves to build qualitative intuition of what stiffness does to interaction curves.

**Hard constraints — no charges, ever:**

1. **Epairs carry NO electric charge. Zero. Not now, not as a future option.** There is no Drude-like physics anywhere in this design. Any text below (inherited from earlier drafts) that discusses charged epairs, Drude oscillators, induced dipoles `μ = Qep δ`, or `Qep≠0` experiments is **void** — retained only as a record of the analysis that led to rejecting the idea.
2. **Epairs interact purely through short-range compact-support correction functions** (zero beyond the cutoff `Rc`). No electrostatics, no long-range terms of any kind.
3. **No epair–epair interactions ever** (neither across fragments nor within one). Epairs only feel the real atoms of the opposing fragment.
4. Consequence: the epair subsystem never needs Ewald/PME or any long-range treatment in production MD — this is a primary design goal of the whole force-field architecture, and the flexible-epair extension must not compromise it.

---

## 0. Key structural facts (read first)

These three facts shape the whole design:

1. **The relaxation is separable per epair.** The model skips *all* epair–epair interactions. An epair only feels the **fixed real atoms** of the other fragment. Its equilibrium displacement δ is therefore an **independent 3D minimization per epair** — there is no mutual induction between epairs (not even within one molecule). Consequences: (a) a damped 3×3 **Newton** step per epair (with the interaction Hessian `H_intra = ∂²E_inter/∂δ²`) converges in ~2–4 iterations and yields a residual force as a rigorous convergence measure — fixed-point iteration `δ ← (1−β)δ + βCF` is the wrong algorithm; (b) since the epair–epair terms are absent, there is **no screening and no classical polarization catastrophe**; runaway is still possible because SR/Coulomb attraction can overpower the spring; (c) linear response `δ = C·F` is just the *first* Newton step, valid only when the spring dominates the interaction curvature (`K ≫ H_intra`).
2. **The state validity contract is the central design problem.** Energies and gradients are only correct if δ is self-consistent at the current parameters x. Any change of x, C, `Lepairs`, or sample set invalidates stored δ. The design must specify *who relaxes δ, when, and how staleness is prevented* (§4.1.9).
3. **The outer alternation is not a descent method.** Refitting x at frozen δ minimizes the *upper bound* `E(x,δ_old) ≥ E*(x)`, not the true objective. The true objective `Σw(E*(x)−Eref)²` can increase; the loop may stall or cycle. It needs monitoring of the true objective (costs one extra relaxation per check) and damping of x-updates if it misbehaves.

---

## 1. Context — what exists now

### 1.1 Model
Dimer samples: two **rigid** monomers (fragment J = atoms `[0,n0)`, fragment I = atoms `[n0,natoms)`), reference energy `Eref` from ωB97M DFT rigid scans (`tests/tFitREQ/wb97m_input/*.xyz`, e.g. `H2O-D1_H2O-A1.xyz`; more in `~/Desktop/CARBSIS/wb97m-split/`). Only cross-fragment pairs are evaluated.

- **Real–real:** Morse + Coulomb, `E = E0[(1+H)e² − 2e] + Qi Qj C/r`, `e = exp(−k(r−R0))`. RESP charges and Morse params are fixed.
- **Epairs** (dummy atoms, "E", "E_h", ...): virtual sites placed rigidly by `fillTempArrays()`:
  `apos[iE] = apos[iX] + dirs[j] * Lepairs` (`Lepairs=1.0` Å, `dirs[j]` unit vector from `MMFFBuilderBase`).
- **Epair–real:** Coulomb (with epair charge `Qep`, host charge reduced by `Qep`) + short-range (SR) correction. **Epair–epair pairs skipped** — but see the inconsistency in §1.3.
- **SR basis** (single implementation `getEpairSR()`), linear, compact support, `u=r/Rc`, `Rc=3.0` Å:
  `E_SR(r) = Σ_p c_p φ_p(r)`, with powers f², f³, f⁴… (sequential) or f², f⁴, f⁸… (doubling) of the envelope `f` (polyExp `f=1−u`, polyGauss `f=1−u²`, smoothstep `f=1−3u²+2u³` starting at f¹). One coefficient set **per epair type**, independent of the partner atom type. Default `npow=2`.

### 1.2 Current fitting
- **Linear fit (main path):** `b = Eref − Ebase`, streamed normal equations `AᵀWA, AᵀWb` in C++ (`buildNormalEqs_Epair` → `evalSampleBaseAtoms` + `evalSampleCorrectionPhi`), solved in Python (`linear_solve`, `nnls_solve`). Weights from `compute_fit_weights()` (Boltzmann × soft clamp) — computed from **reference** energies (verified in `fitreq_backend.py:158`), so weights do **not** change when the model improves. Good.
- **Filter problem:** the C++ filter (`smoothWeight`/`DiscardOverRepulsive`, `iWeightModel`, `EmodelCut`) uses the **model** energy. Relaxation systematically lowers model energies, so the active sample set changes between outer iterations and the objective becomes a moving target. The filtered sample set must be frozen across the outer loop (or the instability documented and watched).
- **Invariant:** `Emodel = Ebase + φᵀx` to machine precision (`verify_consistency.py`).
- **Relaxation (gradient descent, nonlinear path):** `fit.run()`, must use same weights/filter (two-path parity rule).

### 1.3 Caveats discovered while planning
- In the current CPU/GUI path (`buseTypeQ=false`) **epair charges are 0** (set to zero to fix uninitialized memory, `doc/debug_reports/2026-07-11_*`). Today the only force acting on an epair is the SR correction, not Coulomb.
- **Latent inconsistency (blocks charged epairs):** `evalSampleBaseAtoms` skips epair–epair Coulomb, but `evalExampleDerivs_*_SR` include the epair–epair *Coulomb* term (only the SR correction is skipped there). With `Qep=0` this is invisible; with `Qep≠0` it breaks the core identity `Emodel = Ebase + φᵀx`. Must be fixed consistently in all three functions *before* enabling epair charges.
- The epair-on-H Coulomb singularity (`doc/debug_reports/2026-07-13_zdirection_nan_coulomb_overlap.md`) is softened (`r = sqrt(d² + r_safe²)`, `r_safe=1e-4`), so nothing diverges — but near `r ~ r_safe` the force is still enormous and the second derivative ~1e12, which destroys any relaxation. Charged epairs need real damping (Gaussian/Boys-like `erf` damping of 1/r, or a much larger effective softening for epair–atom pairs).
- `evalSampleCorrectionPhi` uses plain `norm()` while the model uses the softened distance. With `r_safe=1e-4` the difference is ~5e-9 relative — harmless now, but should be aligned since forces will use the softened form.

### 1.4 Prior notes on this idea
`~/git/FireCore/doc/DevNotes/ToDo_Fit_Hbond_GPU.progress.md` (author's notes): *"Polarizability by fitting force constants of springs attaching epairs to host; harmonic relaxation dX = K⁻¹F; Hessian from intramolecular FF (MMFF); only epairs move, so mismatch of DFT vs FF equilibrium geometry does not matter (epairs are hidden DOF)."* Nothing implemented anywhere. (The existing "Hessian" code in `FireCore-fitREQH` is a parameter-space Hessian of the fit error for soft-mode analysis — unrelated.)

---

## 2. Physics

### 2.1 Flexible epair energy
Each epair gets a displacement `δ_e` (3-vector) from its rigid site, restrained by a 3×3 stiffness `K_e` (compliance `C_e = K_e⁻¹`):

```
E*(x) = min_δ  [ E_inter(x, δ) + ½ Σ_e δ_eᵀ K_e δ_e ]
```
Host atoms never move: the DFT scans use rigid monomers, so they contain electronic but no nuclear relaxation; the epair deflection models the electronic response.

### 2.2 Per-epair separability and the correct inner solver
Because epair–epair interactions are skipped, each epair's objective is independent:
```
min_{δ_e}  g_e(δ_e) = E_intra-fragment-interactions(p_host + d·L + δ_e) + ½ δ_eᵀ K_e δ_e
```
3 unknowns per epair. The right solver is a few **damped Newton** steps:
```
H_tot = K_e + H_intra(δ) ,    H_intra = ∂²E_inter/∂p_e² (3×3, symmetric)
δ ← δ − H_tot⁻¹ ∇g ,   with step-length cap  |Δδ| ≤ dmax (trust-region flavour)
```
The SR part of `H_intra` is cheap: it is evaluated in the same pair loop as the force (outer-product terms `E''·ûûᵀ + (E'/r)(I−ûûᵀ)`). Convergence is checked by the **residual force** `|∇g|`, which is a rigorous measure, unlike the step size of a fixed-point iteration. Failure modes: `H_tot` not positive definite (attraction overpowering the spring) or the step cap hit repeatedly — both are physically meaningful events (spring too soft for the contact regime) and should fail loudly **with the sample index and geometry written out** before aborting.

`H_intra` caveats: it is not positive semi-definite in general. The tangential SR curvature `E'(r)/r` diverges as `r→0` for bases with nonzero slope at the origin, and Coulomb curvature diverges as `r_safe⁻³` at overlap — another reason the singularity must be genuinely damped for charged epairs, and why a trust cap is not optional.

### 2.3 Interpretation — what flexible neutral epairs actually do
- **~~Charged epairs (Drude)~~ — VOID (§0.0: no charges on epairs, ever).** Retained only as a record: the original polarization motivation came from the Drude analogy, where charge-bearing epairs would deflect angularly in the partner's electric field. That mechanism does not exist in this model.
- **Neutral epairs (the only case):** the force on an epair comes only from the SR correction, which is central (radial, along the epair–atom line). The response is **radial migration and deformation of the SR shape** — the SR interaction re-positions itself toward/away from the partner. Since the force is central about the *partner atom* rather than the host–epair axis, it generally also has a transverse component, so some angular redistribution of the SR shape occurs as well. The point of the feature is not extra physics — it is **consistency**: production MD runs with spring-attached flexible epairs (stiffness of UFF bonded magnitude, needed for constraint-free stable dynamics), so the fitted SR coefficients must be the ones that reproduce the reference interaction curves *when the epairs are allowed to relax as they will in production*. Fitting rigid and running flexible would systematically shift the interaction curves (the stiffness-mismatch error). Scale estimate: typical SR force ~0.1–1 eV/Å; with UFF-like springs (`k∥ ~ 20–30 eV/Å²`, `k⊥ ~ 2–5 eV/Å²`) the deflection is ~0.005–0.05 Å — small but systematic, concentrated exactly in the repulsive/contact region where forces are large.

### 2.4 Two properties that keep it simple
1. **Envelope theorem.** At self-consistent `δ*`, `∂E*/∂x = ∂E_inter/∂x |_{δ*} = φ(δ*)`. A linear fit with δ frozen at δ* has the *exact* gradient of the flexible objective — **provided δ is truly converged** (residual force small); a half-relaxed δ silently breaks this. The fixed point of the alternation "relax δ → linear refit x" is a stationary point of the true objective `Σ w (E*(x) − Eref)²` — but the iteration is not guaranteed to converge to it (§0.3).
   Also `∂E*/∂K = ½ δ*δ*ᵀ` — cheap sensitivity for stiffness refinement.
2. **Compliance is NOT cleanly linear.** `ΔE = −½(C∥F∥² + C⊥F⊥²)` is linear in C only at frozen forces evaluated at one geometry/parameter set — a perturbative construct, inconsistent when x moves. And the elastic term `½δᵀKδ` is linear in **K** (stiffness), not C. There is no exact way to fit stiffness inside the linear least squares; see the revised Stage 1/3 in §3.
   Note also the mixed units: `E_pair [eV] = c [eV]·φ`, stiffness `k [eV/Å²]`, compliance `C [Å²/eV]`, force `F [eV/Å]`, `δ [Å]`. Parametrize by **stiffness** `k∥, k⊥` (more physical, bounded away from 0) rather than compliance.

### 2.5 Stiffness model
Per epair type, two parameters in the epair local frame (`d = dirs[j]`):
```
K_e = k∥ d dᵀ + k⊥ (I − d dᵀ)      C_e = K_e⁻¹ = (1/k∥) d dᵀ + (1/k⊥)(I − d dᵀ)
```
(k∥ ↔ bond stretch, k⊥ ↔ angle bend ≈ L²·k_ang.) Block-diagonal per epair — trivially inverted analytically. Later options: in-plane/out-of-plane anisotropy (needs a 2nd local axis), or 3×3 blocks from an MMFF Hessian. Because epair bonds/angles in MMFF are arbitrary anyway, per-type parameters are the cleaner source of truth.

---

## 3. Staged algorithm (revised)

| Stage | Description | Solver |
|---|---|---|
| **0 — Rigid** | Existing linear fit → `x₀`. Unchanged. | `buildNormalEqs_Epair` + `linear_solve` |
| **0.5 — Effect-size estimate** | At `x₀`, compute per-sample forces `F` at δ=0 and `ΔE_linresp = −½Σ FᵀCF` for a few trial stiffnesses. If the energy gain is ≪ the residual fit error, the whole feature is pointless for uncharged epairs — decide Q1 before writing more code. | force evaluation only |
| **1 — Stiffness scan** | 2D grid scan over `(k∥, k⊥)` (shared across epair types, or per-type sequential). At each grid point: full relax + refit x, record true objective `Σw(E*−Eref)²`. Directly shows sensitivity to stiffness, avoids the inconsistent linear-in-C construct. Cheap: each point is one relaxation + one small linear solve. | Newton relax + `linear_solve` |
| **2 — Outer loop at fixed k** | Repeat: (a) relax δ to convergence at current x; (b) build normal equations at frozen δ (φ, Ebase incl. elastic energy); (c) solve → x_new, damped update `x ← (1−γ)x + γx_new`; (d) check true objective (requires relaxation — accept the cost every few iterations); stop when `max|Δx| < tol` and true objective converged. | existing linear fit at frozen δ |
| **2b — Inner loop** | Per outer step: damped Newton per epair (§2.2), `niter ~ 5–10`, residual-force tolerance. `niter=1` with `H_intra` neglected ≡ linear response. | new C++ loop |
| **3 — (optional) Refine k** | Envelope sensitivity `∂E*/∂K = ½δ*δ*ᵀ` summed over samples — only valid at converged δ*. Or just refine the Stage-1 grid. | later |

Notes:
- **The frozen-δ linear fit is exact-linear** (elastic term doesn't depend on x) and the invariant `Emodel = Ebase + φᵀx` continues to hold at frozen δ — this is preserved deliberately.
- **The linear-in-C columns idea from v1 is dropped** as a fitting method (internally inconsistent, see §2.4.2). The force-squared columns can remain as a **diagnostic** (how much energy is available from polarization at the rigid geometry), but not as a solver.
- **Freeze the sample filter set** across the outer loop (§1.2).

---

## 4. Implementation (surgical, modular)

### 4.1 C++ (`cpp/molecular/FitREQ.h`, or a new `FitREQepairRelax.h` included by it if it grows)

1. **State:** `AddedData::dpos` — `Vec3d* dpos=0; // [nep] epair displacement δ`. `null` ⇒ rigid ⇒ all existing behaviour bit-identical. Per-sample relax diagnostics: `int relaxIter; double relaxResid;` (small arrays in `AddedData` or parallel arrays in FitREQ) — needed to detect half-relaxed samples (§2.4.1).
2. **`fillTempArrays()` — the only hot-path change (one line):**
   `apos[iE] = apos[iX] + ad->dirs[j]*lep;  if(ad->dpos) apos[iE].add(ad->dpos[j]);`
   ⇒ `evalSample`, `evalSampleBaseAtoms`, `evalSampleCorrectionPhi` all see displaced epairs automatically.
   **Correction to v1:** `updateAllEpairPositions()` duplicates the placement logic and does *not* use `dpos` — the GUI would visualize rigid epairs. It must be unified to use the same placement code (or apply `dpos` itself), and `dpos` must be exported to Python for arrow plots. The v1 claim "persisted positions see displacements automatically" was wrong.
3. **Elastic energy:** `double evalEpairElastic(const Atoms*)const` = `½ Σ δᵀ K δ`; added in **both** `evalSampleBaseAtoms` and `evalSample` so `Emodel = Ebase + φᵀx` still holds. Returns 0 if `dpos==0`. Its derivative w.r.t. SR coefficients is 0 → existing variational gradients stay correct at converged δ*.
4. **Radial derivative in the single basis implementation:** `getEpairSR(r, coefs, H, dEdcoef, double* dEdr=0)` in the same power loop: sequential `dfp ← dfp·f + fp·df`, doubling `dfp ← 2·fp·dfp`; `df/dr = −1/Rc`, `−2u/Rc`, `(−6u+6u²)/Rc`. Linear basis only; abort loudly if relaxation is requested with `epairBasisType<0`.
5. **`evalEpairForcesHessian(int isamp, Vec3d* Fep, Mat3d* Hep)`:** force **and 3×3 interaction Hessian** for every epair of both fragments, from the other fragment's real atoms: Coulomb (if `Qep≠0`) + SR; softened `r = sqrt(d²+r_safe²)` exactly as in the model; epair–epair skipped; no Morse on epairs. Hessian: `E''ûûᵀ + (E'/r)(I−ûûᵀ)` per pair, accumulated. One function returning both — the Hessian is nearly free inside the same loop, and having it unconditionally avoids a second implementation.
6. **`double relaxEpairs(int niter, double dmax, double tolF)`:** OpenMP over samples; allocate `dpos`; per epair: damped Newton `(K + H_intra + λI)⁻¹∇g` with `|Δδ| ≤ dmax` and `λ` increased on failure (LM flavour); iterate until residual force `|∇g| < tolF` or niter. Store per-sample iteration count and residual. On non-convergence or `H_tot` indefinite: print sample index, epair index, geometry, and abort (fail loud — but print enough state to reproduce). `clearEpairRelax()` frees/zeros `dpos`.
7. **`evalSamplePolarPhi` — diagnostic only** (v1's stage-1 columns `−½F∥², −½F⊥²` per epair type): keep for effect-size estimates (stage 0.5), not for fitting.
8. **Per-type stiffness:** `std::vector<Vec2d> typeKep; // [ntype] (k∥, k⊥)` — separate from `typeREQs` (whose 4 slots are the SR coefficients). **Trap to avoid:** `bEpairDistByType` already uses `typeREQs[epairType].w` as Lepairs — which collides with coefficient c₃ in linear-basis mode. Don't reuse; keep separate arrays.
9. **State-validity contract (the important one):**
   - relaxation happens **only** inside `relaxEpairs()`, called explicitly from Python; energy evaluation never relaxes implicitly (keeps evaluation pure and cheap, keeps the linear-fit path streaming);
   - any C++ entry point that changes x (`typesFromDOFs`/`setTypeToDOFs`), `Lepairs`, or stiffness marks δ **stale** (generation counter `epairGen++`);
   - `buildNormalEqs_Epair` and `evalSamples*` check the generation counter: if δ is stale while `dpos` is non-null, print a loud warning (or abort — decide; leaning to abort, since silently fitting at inconsistent geometry is exactly the bug class this project fights);
   - `clearEpairRelax()` resets to rigid mode; `C=0`/`k→∞` is *not* needed as a special case since `dpos==null` is the rigid mode.
10. **Mode flag + GPU honesty:** `int epairRelaxMode` (0=rigid,1=frozen-δ). The OpenCL path (`cl/FitREQ.cl`) is untouched by this design — CPU/GPU parity is broken whenever the mode is on. The GPU derivative tests must either force mode 0 or the divergence must be documented; long-term the relaxation could move into the kernel (out of scope now).

Cost: one force+Hessian evaluation per Newton step ≈ 1.2× an energy evaluation, `niter ~ 5` per relaxation, O(Nᵢ·Nⱼ) per sample. Normal-equation assembly unchanged. Memory: `nep`(Vec3d + int + double) per sample.

### 4.2 Python
- `pyBall/FitREQ.py`: thin wrappers `setEpairStiffness(ityp,kpar,kperp)`, `relaxEpairs(niter,dmax,tolF)`, `clearEpairRelax()`, `getEpairDisp()` (δ vectors + per-sample iters/residuals), `evalEpairForces()` (for tests/diagnostics).
- `tests/tFitREQ/fitreq_backend.py`: orchestration `fit_flexible_epairs(session, ...)` implementing stages 0.5→1→2; prints Σw|err| and RMSD after each stage/outer step (**unbuffered**, per project rules); uses existing `compute_fit_weights` and `setFilter`; freezes the filtered sample set for the outer loop.
- Thin headless script `tests/tFitREQ/fit_flexible_headless.py`, plots to `tests/tFitREQ/out_flex/`:
  - true objective + Σw|err| vs outer iteration (catches the non-descent pathology),
  - rigid vs flexible 2D energy maps and difference maps,
  - epair displacement arrows on the scan geometry (needs `getEpairDisp` export),
  - per-sample relax iterations/residuals as a map over the scan grid (convergence quality — half-relaxed regions will light up).
- GUI (`gui_fitreq_pg.py`): later, separate step — toggle flexible mode, stiffness spin boxes, color/arrows on epairs by |δ|. Before touching it, read `doc/AGENTS/common_caveates.md` (pyqtgraph axis order etc.).

---

## 5. Verification (defined before coding)

0. **Effect size (do first):** at the rigid-fit solution, `ΔE_linresp` vs residual fit error for trial stiffnesses. Decide Q1 on this evidence.
1. **`dEdr` parity:** analytic vs central finite difference, 3 basis types × 2 power schemes (~1e-8 rel).
2. **Force parity:** `evalEpairForcesHessian` F vs FD of `evalSample` energy w.r.t. displacing one epair via `dpos`.
3. **Hessian parity:** `H_intra` vs FD of the force (~1e-6 rel).
4. **Consistency identity with δ≠0:** `Emodel = Ebase + φᵀx` to ~1e-14 (extend `verify_consistency.py`).
5. **Rigid limit:** `dpos=null` reproduces Stage-0 numbers bit-exactly; all existing headless tests pass unchanged.
6. **Perturbative vs explicit:** for large k (small response), explicit relaxed energy gain matches `−½FCF` to leading order.
7. ~~Drude analytic case~~ — **VOID** (no charges on epairs, §0.0).
8. **Variational:** with converged δ, `E* ≤ E_rigid` at fixed x, per sample.
9. **Convergence quality:** every sample's residual below tol before the linear solve; test that a deliberately under-relaxed δ (niter=0) is caught by the staleness/residual checks.
10. **Fit level:** Σw|err| (stage 2) ≤ (stage 0) on H₂O–H₂O y and z scans; report stiffness, `max|δ|`, and the true-objective trace.

## 6. Implementation order
1. `dEdr` + forces/Hessian (4.1.4–5) + tests 1–3
2. state + placement + elastic + unified `updateAllEpairPositions` (4.1.1–3) + test 4–5
3. Newton relax + staleness contract (4.1.6, 4.1.9) + tests 8–9
4. stage 0.5 effect-size script → **decision point on Q1**
5. stiffness scan (stage 1) → outer loop (stage 2) + test 10
6. headless diagnostics/plots → docs (`doc/status.md`, debug report) → GUI

---

## 7. Open questions (updated with verdicts from the review)

- **Q1 — Epair charge. Resolved 2026-11-29 (final): NO charges on epairs, ever — not even as an optional experiment** (§0.0 hard constraints). Epairs interact purely by short-range compact-support functions. All Drude/charged analysis in this document is void.
- **Q2 — Stiffness source.** Resolved: per-type `(k∥, k⊥)` parameters. MMFF Hessian not needed — epair bonds are arbitrary there anyway.
- **Q3 — Fit stiffness linearly?** Resolved: no linear fitting for now — internally inconsistent (§2.4.2). **Decided 2026-11-29: scan a few stiffness values (3–5) systematically, plot interaction curves, build qualitative intuition first; fitting stiffness may come later once its qualitative effect is understood** (§9.2).
- **Q4 — Which epairs relax.** The question as posed in v1 was confused: the energy loop already covers both fragments' epairs symmetrically (`bEpi`/`bEpj` branches); the one-sidedness is only in the derivative accumulation, which doesn't affect positions. So: **all epairs relax**, no choice needed.
- **Q5 — Inter-fragment Hessian.** Resolved: yes, from the start — it's nearly free in the force loop and enables the Newton solver. Fixed-point iteration rejected.
- **Q6 — Stability.** No classical polarization catastrophe exists here (no epair–epair coupling). Remaining risks: spring overpowered by attraction near contact, and indefinite `H_tot`. Mitigation: step cap + LM damping + fail-loud with full diagnostics. Reassess after seeing how often it triggers.
- **Q7 — Anisotropy.** Open. Start with `k∥, k⊥` (needs only `dirs[j]`); sp² acceptors may need in-plane/out-of-plane splitting later (requires a second local axis — check whether `MMFFBuilderBase` can supply it).
- **Q8 — GPU.** Open. Accept CPU-only flexible mode initially; enforce `epairRelaxMode=0` in GPU parity tests.

## 8. Minor issues found while reading the code
1. `evalSampleCorrectionPhi` uses plain `norm()` while the model uses `sqrt(d²+r_safe²)` (~5e-9 relative difference now; align when touching the code).
2. `updateAllEpairPositions` duplicates placement logic — unify with `fillTempArrays` (needed anyway for visualization correctness).
3. `bEpairDistByType` reuses `typeREQs[epair].w`, colliding with SR coefficient c₃ in linear-basis mode — latent trap, don't extend this pattern.
4. Epair–epair Coulomb inconsistency between `evalSampleBaseAtoms` and `evalExampleDerivs_*_SR` (§1.3) — latent bug for `Qep≠0`. **Decided 2026-11-29 (see §9.5): make epair–epair interactions structurally absent in all three functions. This is not a bug to fix but the intended model.**

## 9. Implementation review

The first implementation should support CPU Morse-SR (`imodel=5`), neutral epairs, fixed real-atom parameters and charges, and a supported linear SR basis. Validate **effective** epair charges, since charge sourcing and overrides happen during placement. Both fragments' sites can move, and each site sees only the opposing fragment's fixed real atoms. This gives independent 3D problems. Keep stiffness separate from `typeREQs` and reject `bEpairDistByType` in the prototype because it reads the fourth SR coefficient as a placement distance. [Model dispatch](../../cpp/molecular/FitREQ.h#L1423) · [Charge and placement in `fillTempArrays()`](../../cpp/molecular/FitREQ.h#L1067)

### 9.1 Energy, derivatives, and inner minimization

For one site, minimize the sum of its **inter-fragment** pair energies and its spring energy. The rigid anchor is $p_0=p_{\rm host}+L\hat a$, where $\hat a$ is the normalized site direction, i.e. `ad->dirs[j]` exactly as used in `fillTempArrays()` — same vector, same sign convention, no rederivation. Use the same softened distance as the energy. For pair displacement $d=p_{{\rm epair}}-p_{{\rm atom}}$, $s=\sqrt{d^\mathsf{T}d+\epsilon^2}$, and pair energy $V(s)$,

$$
\nabla_d V=\frac{V'(s)}{s}d,\qquad
\nabla_d^2 V=\frac{V'(s)}{s}I+
\left(V''(s)-\frac{V'(s)}{s}\right)\frac{dd^\mathsf{T}}{s^2}.
$$

The force is $-\nabla_d V$. At exact overlap the softened gradient is zero and the Hessian is finite and isotropic. Its magnitude may still be large for small $\epsilon$. Extend `getEpairSR()` to return optional first and second radial derivatives from the same power loop. Use the same distance and cutoff decisions for the flexible energy, force, Hessian and fit columns. The legacy column builder uses plain `norm()`, which can change cutoff membership as well as basis values. Keep legacy numerics during the prototype and verify the identity with nonzero coefficients and displacements in the flexible path. The leading basis functions are generally $C^1$ with a jump in second derivative at the cutoff. In the production solver the backtracking line search absorbs this curvature jump — no special handling needed. The one-sided-difference care applies only to the *finite-difference verification* of the analytic Hessian near the boundary. [`getEpairSR()`](../../cpp/molecular/FitREQ.h#L2068) · [`evalSampleCorrectionPhi()`](../../cpp/molecular/FitREQ.h#L1319) · [Softened distance in `evalExampleDerivs_MorseQ_SR()`](../../cpp/molecular/FitREQ.h#L2363)

Use a shifted 3×3 Cholesky solve for the Newton direction and backtrack on the actual site energy. Indefinite curvature at an intermediate iterate calls for a shift. A stationary endpoint with negative curvature fails the minimum check. Record the residual force and minimum curvature of the unshifted Hessian. A small residual can permit substantial displacement error along a soft mode. A step cap limits one update. If a physical displacement bound is needed, give it separate semantics and report bound-active results using a constrained stationarity check. Start with the rigid anchor as a valid energy reference. Compare rigid and warm starts on difficult contacts to detect multiple branches before treating the result as a unique relaxed surface. The first Newton step solves $(K+H_{\rm inter}(0))p=F(0)$. The spring-only estimate $K^{-1}F(0)$ is valid when interaction curvature is small relative to $K$.

### 9.2 Physical interpretation and effect-size gate

An SR pair force is central about its partner, so it can have a large component transverse to the **host–epair** axis. Neutral flexible sites can shift angular minima through short-range deformation. They do not produce an induced electric dipole. For small rotations, $\delta_\perp\simeq L\theta$ gives $k_\perp=k_{\rm ang}/L^2$.

Run the gate before implementing the full minimizer. At rigid-fit coefficients, measure $F_\parallel$, $F_\perp$, the trial displacements $K^{-1}F$, and $\Delta E\simeq-\tfrac12\sum_e F_e^\mathsf{T}K_e^{-1}F_e$ on both scan planes. With residual $r=E_{\rm model}-E_{\rm ref}$, the predicted change in weighted squared error is $w(2r\Delta E+\Delta E^2)$. Lowering the energy can worsen overbinding. Project the weighted correction onto the existing weighted basis and inspect the part outside its span to see what a rigid coefficient refit could already absorb. Assess held-out angular slices or complexes. **Stiffness selection (decided 2026-11-29):** scan stiffness systematically over a few values (3–5 per type, logarithmic spacing, e.g. `k⊥ ∈ {1, 5, 25, 125} eV/Å²` — exact range set by the gate's `K⁻¹F` displacements) and plot the resulting interaction curves (distance scans at fixed angle, angular scans at fixed distance, overlaid against rigid and reference). The goal is qualitative intuition for what stiffness does to the curve shapes; quantitative fitting of stiffness comes only after that intuition exists. [Reference weighting](../../tests/tFitREQ/fitreq_backend.py#L158) · [Per-type column mapping in `buildPairFits()`](../../cpp/molecular/FitREQ.h#L1257)

**(VOID 2026-11-29 — charged epairs are excluded entirely per §0.0; this paragraph is retained only as a record of the analysis.)** Treat charged epairs as a separate model decision. The linear baseline skips epair–epair Coulomb, while the full Morse-SR evaluator adds it. Omitting that term everywhere can leave a spurious $1/R$ interaction between neutral fragments whose epair charge sums are both nonzero. Host compensation preserves total charge, but the cancellation requires the complete pair sum. Full displaced electrostatics couples the inner solves. A separable approximation could replace a site–site pair energy $U(\delta_i,\delta_j)$ with $U(\delta_i,0)+U(0,\delta_j)-U(0,0)$, which preserves the rigid energy and omits mixed displacement coupling. Validate permanent multipoles, far-field cancellation and short-range damping before choosing either model. Give charges their own field since `typeREQs.z` also holds an SR coefficient. In the weak uniform-field limit the host-compensated dipole change is $q\delta$ and the energy change is $-\tfrac12\mathbf E^\mathsf{T}(q^2K^{-1})\mathbf E$. [`fillTempArrays()` charge sourcing](../../cpp/molecular/FitREQ.h#L1105) · [`evalSampleBaseAtoms()` exclusions](../../cpp/molecular/FitREQ.h#L1293) · [`evalExampleDerivs_MorseQ_SR()` Coulomb](../../cpp/molecular/FitREQ.h#L2363)

### 9.3 Outer fit and objective

At a converged minimum on a differentiable branch, the envelope derivative is $J_s=\phi_s(\delta_s^*)^\mathsf{T}$. Holding displacements fixed gives the exact affine energy in $x$ for that geometry, and gives the Gauss–Newton residual model $r+Jp$ for a coefficient step $p$ in the relaxed problem. With fixed weights and a consistent prior, a nonstationary unconstrained Gauss–Newton step is a descent direction for a sufficiently small step. A full step can increase the relaxed objective. Re-relax and score every candidate before accepting it. Reuse accepted energies and basis rows on the next iteration. Include fixed coefficients in the current residual and restrict the Jacobian columns to the coefficients being fitted. Where bounds are required, solve a bounded subproblem. The existing GUI solves and then clips. Each stiffness-grid point needs comparable inner and outer convergence criteria, and any regularization used in the step must also appear in the acceptance objective. [`buildNormalEqs()`](../../cpp/molecular/FitREQ.h#L1359) · [GUI coefficient selection and clipping](../../tests/tFitREQ/gui_fitreq_pg.py#L1225)

Use one fixed weight array and one reference-energy convention for the fit and its reported metrics. The current CPU `evalSampleError()` has the model-energy filter commented out. `buildNormalEqs()` also reads the supplied weights directly. If an optional mask is desired, construct it explicitly and apply it identically to rigid, trial, and accepted results. Use the explicit residual to score the trial. Report conditioning and compare an ill-conditioned solve against QR/SVD on the weighted design rows, since the normal equations square the design condition number. Before using the current `nnls_solve()`, correct or independently validate its normal-equation conversion. For $A=LL^\mathsf{T}$ and RHS $b$, the least-squares inputs are $L^\mathsf{T}$ and $L^{-1}b$. [`evalSampleError()`](../../cpp/molecular/FitREQ.h#L1570) · [`buildNormalEqs()`](../../cpp/molecular/FitREQ.h#L1359) · [`nnls_solve()`](../../tests/tFitREQ/linear_fit.py#L58)

### 9.4 State ownership from C++ through Python and the GUI

- **C++ model.** Use an explicit flexible evaluation context with a parameter snapshot, per-sample scratch space, and an accepted result. Include basis settings, placement, stiffness, effective charges and sample identity in the context. Share placement and radial evaluation with existing code. The flexible baseline includes the elastic energy so the frozen-geometry identity is $E_{\rm model}=E_{\rm base}+\phi^\mathsf{T}x$. Keep trial state separate from the accepted result. A rejected or failed candidate leaves the accepted energies and geometry intact. A counter on C++ setters cannot detect writes to the live `typeREQs` buffer. Leave legacy `getEs()`, `fit.run()`, parameter scans, and OpenCL on the rigid API. [`evalSample()` and its persistent positions](../../cpp/molecular/FitREQ.h#L1423) · [`getEs()`](../../cpp/libs/FitREQ_lib.cpp#L282) · [Writable C ABI buffer](../../cpp/libs/FitREQ_lib.cpp#L364) · [Direct writes in `FitReqSession.evaluate()`](../../tests/tFitREQ/fitreq_backend.py#L424)
- **C ABI and Python.** Expose batched evaluation and diagnostic calls with explicit shapes, ownership and status codes. Validate input in the binding and raise an error in Python with sample and site indices after C++ returns. Aggregate worker failures after the OpenMP region. Put the fit loop in the existing backend, shared by the headless and GUI entry points. Keep ctypes declarations in `pyBall/FitREQ.py` and the solve in `linear_fit.py`. [Existing batched binding](../../pyBall/FitREQ.py#L233) · [`FitReqSession`](../../tests/tFitREQ/fitreq_backend.py#L360)
- **Visualization and debugging.** Map accepted values in original sample order through `session.seq`. The existing atom overlay reads frame 0 and displays one fragment. For flexible results, use the selected frame and show both fragments' rigid anchors and displaced sites in the same projection as the scan. Export sample and host/site indices, displacement, elastic energy, residual, curvature and status from the same accepted result. Failure dumps should use the failed candidate geometry with matching settings. Keep `Σ weighted |error|` visible and report weighted RMSE separately because acceptance targets squared loss. [`parse_xyz_to_grid()`](../../tests/tFitREQ/fitreq_backend.py#L112) · [`_update_atom_overlay()`](../../tests/tFitREQ/gui_fitreq_pg.py#L527) · [Existing weighted-error display](../../tests/tFitREQ/gui_fitreq_pg.py#L649) · [`updateAllEpairPositions()`](../../cpp/molecular/FitREQ.h#L3263)
- **Performance.** Relaxations are cheap by design intent (decided 2026-11-29): the inner solver should be implemented as efficiently as possible precisely so that we can afford *many* relaxations — every trial in the outer accept loop, the stiffness scan, and later hyperparameter/initial-condition studies. Precompute fixed real–real energy and opposing real-atom indices once per sample and configuration. Inner iterations touch only epair–real pairs. Use energy-only backtracking, thread-local scratch and sample-level parallelism. Measure total pair evaluations, retries, accepted and failed iterations, and end-to-end time before deciding on neighbor lists or other optimizations. The Hessian overhead and iteration counts in v2 are unmeasured estimates. [Existing baseline pair loop](../../cpp/molecular/FitREQ.h#L1278) · [Existing sample-level OpenMP loop](../../cpp/molecular/FitREQ.h#L1680)

### 9.5 Design goals and non-goals (decided 2026-11-29)

These are constraints on the **default production model**, not just the prototype:

1. **Epairs are neutral.** `Qep = 0` always in the default setup. They carry only the short-range compact-support correction (zero beyond `Rc`). The same holds for σ-hole sites. No induced point-charge electrostatics.
2. **No epair–epair interactions, ever.** Epairs (and σ-holes) interact only with real atoms of the opposing fragment — not with each other, neither across fragments nor within one. This applies to both the SR correction and any residual Coulomb term. Structurally enforce this in all evaluators (`evalExampleDerivs_*_SR` currently still includes the epair–epair Coulomb term — invisible at `Qep=0`, but remove it so the model is what the document says). This preserves per-epair separability **permanently** — it is not an implementation convenience but a design goal.
3. **Short-range only — no long-range solver needed.** Because epairs are neutral and their interactions are compact-support, production molecular dynamics with this model needs **no Ewald/PME or any long-range electrostatic treatment of the epair subsystem**. The relaxation stays a cheap, local, per-epair 3D problem even in large-scale MD. This is the whole point of the design and must not be compromised by later extensions.
4. **VOID — superseded 2026-11-29 by §0.0: charged epairs are excluded entirely, not deferred.** There are no charges on epairs, not even as a non-default experiment. Epairs interact purely by short-range compact-support functions. See §0.0 hard constraints.
5. **Stiffness scan before fitting** (§9.2): a few values, plotted interaction curves, qualitative intuition first.
6. **Cheap relaxation is a feature** (§9.4 performance): implement the inner loop for speed so that many relaxations (outer-loop trials, stiffness scans, hyperparameter and initial-condition sensitivity studies) are affordable.

### 9.6 Verification and implementation order

1. Add the rigid effect-size diagnostic first. Use its signed error change and transverse response to decide whether to build the neutral relaxation path.
2. Verify energy, force and Hessian at ordinary contacts, overlap, and on either side of the cutoff. Assert the frozen energy identity with nonzero coefficients and displacements, test rotations and fragment exchange, and verify legacy rigid regression independently. The current consistency script uses a machine-specific fixture path and prints discrepancies. Use a portable fixture and scale-aware assertions for the new check. [`verify_consistency.py`](../../tests/tFitREQ/verify_consistency.py#L9) · [Current comparison](../../tests/tFitREQ/verify_consistency.py#L77)
3. Verify the inner solver against a quadratic problem and the stiff-spring limit. Check that successful interior endpoints satisfy force and minimum-curvature criteria and have energy at most equal to the rigid starting energy, within tolerance. Exercise a saddle, an iteration-limit failure and a rejected trial. Check serial/OpenMP parity and verify that failure leaves the accepted state intact.
4. **Stiffness scan before any outer-fit work (decided 2026-11-29):** with the verified solver but frozen coefficients, scan 3–5 stiffness values per type and plot interaction curves (distance and angular cuts, flexible vs rigid vs reference). Inspect qualitatively: does flexibility move minima, soften angular dependence, deepen wells in the right places? Only then proceed to outer-fit work.
5. Check the relaxed energy Jacobian by perturbing coefficients and re-relaxing. Test monotone acceptance on the stated fit objective, compare with a rigid fit using identical weights, and report held-out angular errors and stiffness sensitivity. Put the headless diagnostics through the same binding before connecting the GUI. Verify on both scan planes that motion, residuals and the displayed energy come from the selected frame and the same accepted result.

---

## 10. Results of the stiffness scan (2026-11-29)

Experiment: H₂O–H₂O full 2D scan (37 angles × 37 distances, ωB97M reference), polyGauss npow=4, rc=4 Å. Three scenarios compared: **A** rigid fit + rigid eval (stiffness-ignorant ideal); **B** rigid-fitted coefficients evaluated flexible (the mistake of fitting rigid but running flexible in production MD); **C** stiffness-aware fit (relax + refit loop) evaluated flexible (correct production). All numbers share the caveat that the base Morse/Coulomb parameters were unfitted defaults, so absolute residuals are large; the mismatch analysis is independent of base error (difference at fixed coefficients).

**Key numbers** (mean |δ| in contact region / max mismatch / production errors):

| stiffness (k∥,k⊥) eV/Å² | max\|δ\| | mismatch max | B err | C err | A err |
|---|---|---|---|---|---|
| (60,6) stiff | 0.055 Å | 0.29 kcal/mol | 9.709 | 9.868 | 9.861 |
| (30,3) UFF-like | 0.107 Å | 0.57 kcal/mol | 9.642 | 9.871 | 9.861 |
| (15,1.5) softish | 0.206 Å | 1.13 kcal/mol | 9.760 | 9.865 | 9.861 |
| (5,0.5) too soft | 0.483 Å | 3.10 kcal/mol | 12.285 | 9.724 | 9.861 |

Findings:
1. **The stiffness-mismatch is real, systematic, and attractive** (relaxation always stabilizes): it is concentrated exactly in the contact/well region where H-bond accuracy matters. At UFF-realistic stiffness (k∥≈30, k⊥≈3 eV/Å²) it reaches ~0.6 kcal/mol — significant against H-bond energies of ~5 kcal/mol. This validates the motivation: fitting rigid but running flexible introduces systematic error; the fit must be stiffness-aware.
2. **The stiffness-aware refit compensates**: coefficients drift significantly (up to ~0.5 for UFF-like stiffness) and the production-mode model recovers the rigid-fit error level. For the too-soft case the ignorant production degrades badly (12.3 vs 9.9) and the aware fit fully recovers it.
3. **Displacements are moderate at UFF-like stiffness**: mean ~0.05–0.1 Å in contact region — small but systematic. At (5,0.5) displacements reach 0.5 Å, physically unreasonable — such soft springs should not be used.
4. Newton relaxation converges cleanly in production-like use: residual forces ~1e-7 eV/Å after few iterations, zero failures across all 1367 samples × all stiffnesses.
5. Caveat for future scans: the SR forces driving relaxation come from fitted coefficients which oscillate (basis overfitting) when the base model is unfitted; a cleaner scan should first fit the base Morse/Coulomb parameters.
6. Preexisting bug found (unrelated to this feature): `evalSamples_omp` segfaults even with the unmodified original code — the OpenMP sample-evaluation path was apparently never exercised (GUI uses `bOmp=False`). Not fixed; `relaxEpairs` uses OpenMP internally and works.

## 11. Fixed-coefficient comparison of relaxation methods

**Author's instruction.** The experiment is about relaxation at finite stiffness. Evaluate and plot the full energy with the dummy sites displaced. The practical approximation is one Hook-law response to the interaction force at the rigid location. Check that approximation against the self-consistent Newton minimum. If their energy profiles agree within the paper's accuracy target, use the simpler approximation for the static comparison.

### Three evaluations of the same model

Keep the real atoms, SR coefficients, rigid anchor lengths, and reference-energy convention fixed across the three curves. Use the same finite stiffnesses for both displaced curves. At each geometry, for each site with unit anchor direction $a$, evaluate the interaction force $F_0$ at zero displacement.

| Curve | Site displacement used in the full energy |
|---|---|
| Rigid reference | $\delta=0$ |
| Hook-law relaxation | $\delta_{\rm H}=K^{-1}F_0=(a\cdot F_0)a/k_\parallel+[F_0-(a\cdot F_0)a]/k_\perp$ |
| Converged Newton relaxation | $\delta_*$ from the spring-plus-interaction minimum, starting at the rigid anchor for the reference calculation |

For each curve evaluate $E(\delta)=E_{\rm inter}(p_0+\delta)+\tfrac12\sum_e\delta_e^\mathsf{T}K_e\delta_e$. Here $E_{\rm inter}$ is the full interaction energy at the indicated geometry and $p_0$ denotes the vector of rigid anchors. The leading estimate $-\tfrac12\sum_e F_{0,e}^\mathsf{T}K_e^{-1}F_{0,e}$ is a diagnostic. Both relaxed curves require explicit energy evaluation at the displaced coordinates, including the spring cost.

The Hook-law step retains only spring curvature. A first Newton step retains $H_0=\nabla^2_\delta E_{\rm inter}(0)$ and solves $(K+H_0)p=F_0$. Setting the Newton iteration limit to one therefore does not implement the Hook-law approximation. Small displacements justify a local expansion. Spring dominance, measured by $\lVert K^{-1/2}H_0K^{-1/2}\rVert$, determines how close the two quadratic predictions are. Check the actual energy gap and residual because curvature can vary across close contacts and SR cutoffs. A Hook-law energy can rise above the rigid baseline in a strongly curved region. Preserve and report such cases.

### Current workflow and next experiment

1. The original scan and audit rerun compare rigid sites with Newton-relaxed sites at the same coefficients. The separate refit curves change coefficients and answer a different question. The Hook-law scan now evaluates the full energy at the explicit Hook-law displacements and compares it with both the rigid and Newton results. A rerun verified all 12 figures and both displaced energies. At the tested isotropic stiffness of 10 eV/Å² and anchor length of 1.5 Å, the maximum Hook-law–Newton energy gap is 0.000118 kcal/mol and the maximum finite-compliance shift in the attractive subset is 0.0677 kcal/mol. [Original scan scenarios](../../tests/tFitREQ/scan_epair_stiffness.py#L100) · [Hook-law scan](../../tests/tFitREQ/hooklaw_vs_newton.py#L64) · [Verified figures and results](epair_stiffness_consistency_analysis.md#81-verified-figures-and-quantitative-comparison)
2. Reuse the existing Python bindings for the first comparison. Clear displacements before measuring $F_0$ with `evalEpairForcesHessian()`. Use the per-sample layout to obtain the site directions and types in epair order. Install the Hook-law displacements with `setEpairDpos()` and evaluate the full model with the same `getEs(bDOFtoTypes=False)` route used by the scan. Clear displacements again before running the independent Newton solve. Check its status, endpoint residual and curvature. A force-only batch kernel can follow if the comparison warrants production use. [`getSampleLayout()`](../../pyBall/FitREQ.py#L81) · [Force and displacement bindings](../../pyBall/FitREQ.py#L312) · [`relaxEpairs()`](../../pyBall/FitREQ.py#L292) · [`getEs()`](../../pyBall/FitREQ.py#L363)
3. For both water scan planes, plot the three full energy profiles on the same reference and plot the two relaxation shifts relative to rigid. Include a panel for $E_{\rm H}-E_*$ so a small difference remains visible on the scale of the full energy. Report weighted mean and maximum absolute gaps, the attractive-subset maximum, displacement differences, the Hook-law residual force $F(p_0+\delta_{\rm H})-K\delta_{\rm H}$, and Newton failures. Include soft cases to identify where the approximation breaks down. Keep stiffness-aware refitting out of this comparison. [Existing plane mapping and plots](../../tests/tFitREQ/plot_epair_profiles.py#L39)
