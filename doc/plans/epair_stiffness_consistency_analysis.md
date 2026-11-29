# Epair anchoring stiffness — production (FireCore MMFFf4) vs fit (FitREQ) consistency analysis

Date: 2026-11-29. Purpose: verify whether the stiffness values used in the flexible-epair fitting scans
are realistic compared to what production molecular dynamics in FireCore actually uses, including the
lever-arm (anchor length) transformation. Written for careful review — please check the derivations.

> [Source and numerical audit (§7)](#7-source-and-numerical-audit) supersedes the production stiffness estimates and the MD interpretation in §§1–6. The water-dimer scans establish static sensitivity to a specified FitREQ spring model.
>
> [Current comparison (§8)](#8-hook-law-versus-converged-relaxation) specifies the displaced-site energies to plot and how to test the single-step approximation.

## 1. Facts — production MMFFf4 (FireCore)

Sources: `cpp/common/molecular/MMFFBuilder.h`, `MMFFf4.h`, `MMFFparams.h`, `cpp/common_resources/AtomTypes.dat`, `BondTypes.dat`.

### 1.1 Radial anchoring (bond spring)
- `MMFFBuilder.h:174-175`: `Lepair = 0.5` Å, `Kepair = 10.0` (eV/Å²).
- The epair is generated as a virtual site `apos[ie] = atoms[ia].pos + hs[k]*Lepair` and anchored by a
  **bond-stretch spring** `bK[k]=Kepair, bL[k]=Lepair` (MMFFBuilder.h:3615-3618, 3772-3775).
- Bond energy in MMFFf4 (`evalBond`): `E = ½·k·dl²` — same ½kδ² convention as our fit implementation.
- **The bond spring is purely radial** — it exerts force only along the host→epair direction.
  Perpendicular (angular) constraint comes entirely from the angular network (below).

### 1.2 Angular anchoring (direction framework)
- Each atom keeps up to 4 unit direction vectors `hs[k]` (sigma bonds AND epairs — epairs are full
  members of the neighbor list, `ngs[k]=ie`). Angles between ALL pairs of directions are constrained:
  `MMFFf4.h:294-296`, either
  - `evalAngleCos`:     `E = K·(cosθ − cosθ0)²`  (cosine-based), or
  - `evalAngleCosHalf`: `E = k·(1 − cos((θ−θ0)/2)-ish)` (half-angle, near-harmonic in θ at small deviation).
- Per-type stiffnesses from `AtomTypes.dat` (columns Kss Ksp Kep Kpp):
  - O:  `Kss = 5.99` eV, `Ksp = 1.6`, `Kep = 1.0`, `Kpp = 0.4`, `θ0 = 104.51°`
  - N:  `Kss = 5.60`, C: `Kss = 6.32` (tetrahedral `θ0 = 109.47°`)
- Units everywhere: eV, Å.

### 1.3 Scale calibration — ordinary bonds in the same force field
From `BondTypes.dat` (E = ½k·dl²): H–O `24.4` eV/Å², H–C `16.5`, H–N `22.2`, C–C `10.1`.
So `Kepair = 10 eV/Å²` ≈ C–C bond stiffness — the epair anchor is as stiff as an ordinary covalent bond,
at the soft end of the covalent range (10–25 eV/Å² = 230–560 kcal/mol/Å²).
This is consistent with the design goal: stiff enough for constraint-free MD, no stiffer than necessary.

## 2. Facts — fit side (FitREQ, FitHBonds repo)

Sources: `cpp/molecular/FitREQ.h` (`fillTempArrays`), scan scripts.

- Epair anchor placement: `apos[iE] = apos[iX] + dir·Lepairs` with **`Lepairs = 1.5 Å` in all our scans**
  (`setGlobalParams(kMorse=1.7, Lepairs=1.5)`; library default is 1.0).
- Flexible-epair energy: `E = ½·k∥·δr² + ½·k⊥·(δx² + δy²)`, displacement δ from the rigid anchor,
  independent per epair (3×3 Newton relaxation). Scanned values: (k∥,k⊥) = (60,6), (30,3), (15,1.5), (5,0.5) eV/Å².
- No angular network on the fit side — the perpendicular stiffness is an isotropic independent spring.

## 3. The lever-arm transformation (key point)

Angular springs do not act on the epair position directly — they act on the **direction** `hs[k]`.
The epair sits at the end of a lever arm of length L. Rotating the direction by δθ moves the epair
perpendicular distance `δ⊥ = L·δθ`.

Take `evalAngleCos` near equilibrium with the other directions approximately fixed
(the covalent framework is much stiffer than the epair interaction forces):

```
E = K·(cosθ − cosθ0)² ≈ K·sin²θ0·δθ²      (since δcos = −sinθ0·δθ)
  = K·sin²θ0·(δ⊥/L)²  =  ½·k⊥·δ⊥²
=>  k⊥ = 2·K·sin²θ0 / L²      per angular spring
```

In water oxygen each epair direction participates in **3 angular pairs** (2 O–H + 1 epair–epair);
if the rest of the framework is approximately fixed, contributions add:

| quantity | production L = 0.5 Å | fit L = 1.5 Å |
|---|---|---|
| k⊥ per spring (O, Kss=5.99, sin²θ0=0.937) | 2·5.99·0.937/0.25 = **44.9 eV/Å²** | 2·5.99·0.937/2.25 = **5.0 eV/Å²** |
| k⊥ total (×3 pairs, rough upper estimate) | ~135 eV/Å² | ~15 eV/Å² |
| k∥ (radial bond spring) | **10 eV/Å²** (Kepair) | — |

Notes on the estimate: the ×3 is an upper bound — the other epair and the H atoms are not infinitely
stiff, so the effective value is lower; but the scaling conclusion is robust.

## 4. Inconsistencies found

1. **Lever arm mismatch (factor 3 in length, factor 9 in stiffness mapping)**: fit anchors epairs at
   **Lepairs = 1.5 Å**, production at **Lepair = 0.5 Å**. This is the biggest inconsistency — it affects
   not just stiffness mapping but the physical position of the interaction sites. The same angular
   stiffness corresponds to 9× different linear stiffness at the two lever arms.
2. **Radial stiffness**: production `Kepair = 10 eV/Å²`; our scan used k∥ = 30 ("UFF-like" case) down to 5.
   The value 30 is **3× stiffer than production** — radial displacements and the flexibility effect were
   underestimated by a factor ~3 in the scan. The soft end of our scan (5) brackets production (10) only barely.
3. **Perpendicular stiffness**: at the production lever arm the angular network implies effective
   k⊥ of order **tens of eV/Å²** — much stiffer than the 3 eV/Å² we used. However, at the fit lever arm
   1.5 Å the same angular physics maps to ~5 eV/Å² per spring — close to what we used. So our k⊥ was
   implicitly "correct for L=1.5" but wrong for production geometry.
4. **Angular potential form**: production uses cosine-based/half-angle springs acting on a *collective*
   direction network; the fit uses independent isotropic perpendicular springs. Conceptually compatible
   (parallel = bond, perpendicular = angular network), but quantitatively the coupling between epairs
   of the same host (shared angular terms) is missing in the fit.
5. **Open question — which anchor length is physically intended?** 0.5 Å is close to where lone-pair
   density actually peaks; 1.5 Å places the site far outside the atom (closer to the interaction partner,
   perhaps deliberately for the fitting of angular dependence). This must be decided before any
   quantitative production-consistency claim: either production moves to the fit geometry, or the fit
   must use Lepair = 0.5.

## 5. Implication for the scan results ("is the effect really so small?")

The flexibility effect in linear response scales as `ΔE ≈ −F²/(2k)` per epair.
Correcting k∥ from 30 → 10 eV/Å² alone makes the radial part of the effect **3× larger**.
Since displacements scale as δ = F/k, visual displacement effects also grow ~3×.
The scan should be re-run with production-faithful values. Proposed consistent sets:

| scenario | k∥ (eV/Å²) | k⊥ (eV/Å²) | rationale |
|---|---|---|---|
| production-faithful, L=1.5 fit geometry | 10 | 5–15 | Kepair=10; angular network mapped at L=1.5 |
| production-faithful, L=0.5 geometry | 10 | 45–135 | same physics at production lever arm |
| our scan "UFF-like" (for reference) | 30 | 3 | what we actually scanned — too stiff radially |

**Unit conversion reference**: 1 eV/Å² = 23.0605 kcal/mol/Å². Kepair 10 eV/Å² = 231 kcal/mol/Å².
UFF bond stiffnesses typically span 300–1000 kcal/mol/Å² (13–43 eV/Å²) — so the FireCore epair anchor
(10 eV/Å²) is at the soft end of UFF bonding range, deliberately soft enough for stable constraint-free MD.

## 6. Open questions for review

1. Should the fit use Lepair = 0.5 Å to match production (and refit everything), or should production
   adopt the fit geometry? What was the original rationale for Lepairs = 1.5 in fitting?
2. Is the cosine-based angular form important (anharmonic at large deviation) or is harmonic-in-angle
   an acceptable approximation for the fitting residuals we care about?
3. Do we need the angular coupling between epairs of the same host in the fit relaxation
   (currently independent 3×3 per epair — would become coupled 3N×3N if included)?
4. Should Kepair in production perhaps be even softer? It is a free design parameter of the engine —
   the fitting scan can inform what range keeps MD stable.

## 7. Source and numerical audit

### 7.1 Production angular stiffness

The FireCore molecular-world path inspected here calls `MMFFBuilder::toMMFFsp3_loc()`. The nearby `toMMFFf4()` call is commented out. The builder defaults for an enabled epair are indeed 0.5 Å and 10 eV/Å². That radial constant is the curvature of the *bond term* at its rest length. A strained bond also contributes transverse curvature $k(r-L)/r$, and the full local Hessian includes the angle and any other active terms. Verify the target executable's assigned parameters and charge settings. Stock FireCore has a charge-transfer-to-epair path, whereas these FitREQ scans use neutral sites. The scans also include both oxygen epairs and hydrogen `E_h` sites, all with the same trial stiffness. [`MolWorld_sp3.h` builder dispatch and charge setup](../../../FireCore/cpp/common/molecular/MolWorld_sp3.h#L1421) · [`MMFFBuilder.h` defaults](../../../FireCore/cpp/common/molecular/MMFFBuilder.h#L174) · [Epair placement and bond assignment](../../../FireCore/cpp/common/molecular/MMFFBuilder.h#L3615) · [`chargeToEpairs()` call](../../../FireCore/cpp/common/molecular/MolWorld_sp3.h#L1543)

For $E=K(\cos\theta-\cos\theta_0)^2$, §3 correctly obtains $E''(\theta_0)=2K\sin^2\theta_0$. The inspected `MMFFsp3_loc` defaults to the half-angle branch, which has $E\simeq K_{\rm code}[1-\cos((\theta-\theta_0)/2)]$ and $E''(\theta_0)\simeq K_{\rm code}/4$. Its builder loads $K_{\rm code}=4K_{ss}$ and $\theta_0=\texttt{Ass}$. The current `O_3` row has $K_{ss}=5.99$ eV and $\texttt{Ass}=104.51^\circ$, with $K_{sp}=0$, $K_{ep}=1$ and $K_{pp}=0$. The nominal half-angle pair contributes one tangent eigenvalue of approximately **24.0 eV/Å² at 0.5 Å** or **2.66 eV/Å² at 1.5 Å**, evaluated at its own angular minimum with its partner fixed. The separate `toMMFFf4()` builder sets `apars.z=1.0` and selects the angle from hybridization. Its default half-angle branch would give a nominal pair value of **1.0 eV/Å² at 0.5 Å**. The 44.9 and 135 eV/Å² values in §3 therefore cannot be used as production stiffnesses. [`toMMFFsp3_loc()` angle assignment](../../../FireCore/cpp/common/molecular/MMFFBuilder.h#L3552) · [`MMFFsp3_loc` default and angle dispatch](../../../FireCore/cpp/common/molecular/MMFFsp3_loc.h#L125) · [`O_3` parameter row](../../../FireCore/cpp/common_resources/AtomTypes.dat#L46) · [`toMMFFf4()` angle assignment](../../../FireCore/cpp/common/molecular/MMFFBuilder.h#L3731) · [`MMFFf4` half-angle evaluator](../../../FireCore/cpp/common/molecular/MMFFf4.h#L59)

Each angle contributes the rank-one tangent matrix $(k_\theta/L^2)uu^\mathsf{T}$ at its individual minimum, with $u$ the unit tangent toward the partner bond. Sum the matrices. For three equal tetrahedral contributions the in-plane eigenvalues are both $1.5k_\theta/L^2$, since the directions are 120° apart. This would give roughly 36 eV/Å² at 0.5 Å in the ideal fixed-neighbor example. Actual water can have angle prestress and movable epairs. For the relaxed response, form the Hessian of the actual isolated monomer around its equilibrium geometry, fix its real-atom frame, and retain the coupled epair blocks. If other coordinates can respond, eliminate them with the Schur complement on the nonzero modes. The factor of nine applies to a fixed angular force law at fixed direction geometry. Changing the site location also changes the interaction forces and calls for a new fit at that anchor.

The live double-precision angle loop calls the overload in `cpp/common/math/Forces.h`, which uses the same half-angle energy as the float overload up to its small numerical regularization. [Angle dispatch in `MMFFsp3_loc`](../../../FireCore/cpp/common/molecular/MMFFsp3_loc.h#L510) · [Double-precision `evalAngleCosHalf()`](../../../FireCore/cpp/common/math/Forces.h#L214)

### 7.2 Reproduced static shifts

Re-evaluated the existing neutral Morse-SR implementation with the local built library and the combined `H2O-D1_H2O-A1.xyz` data. There are 1,367 frames, 666 in the y scan and 701 in the z scan. The minimum reference energy is −4.452 kcal/mol. The calculation used four sequential polyGauss powers, a 4 Å cutoff, the existing Morse/Coulomb baseline, and the scan's reference weights with $k_BT_{\rm weight}=5$ kcal/mol. For each anchor length I fitted rigid coefficients once and held them fixed while minimizing the site positions. The attractive subset is the 390 frames with raw reference energy at or below −2 kcal/mol. Every row shown had zero reported failed frames, a positive endpoint curvature, and no increase over the rigid energy within numerical tolerance. The 0.5 Å rows use independent isotropic transverse springs as sensitivity probes for a separately fitted model. [Scan settings](../../tests/tFitREQ/scan_epair_stiffness.py#L27) · [Existing solver and endpoint checks](../../cpp/molecular/FitREQ.h#L1555)

| Anchor [Å] | $(k_\parallel,k_\perp)$ [eV/Å²] | Max displacement [Å] | Weighted mean shift | Full-scan max shift | Attractive-subset mean / max shift |
|---:|---:|---:|---:|---:|---:|
| 1.5 | (60, 6) | 0.0554 | 0.0328 | 0.2862 | 0.0328 / 0.1042 |
| 1.5 | (30, 3) | 0.1099 | 0.0639 | 0.5700 | 0.0644 / 0.2031 |
| 1.5 | (10, 15) | 0.0223 | 0.0176 | 0.1357 | 0.0194 / 0.0487 |
| 1.5 | (1, 1) | 0.3217 | 0.2157 | 1.7999 | 0.2406 / 0.5990 |
| 0.5 | (10, 24) | 0.0627 | 0.1111 | 0.8730 | 0.1281 / 0.4496 |
| 0.5 | (10, 45) | 0.0627 | 0.0928 | 0.6279 | 0.1117 / 0.4101 |

Shifts are magnitudes of the lowering in kcal/mol. The dependence on stiffness is real, and the small whole-scan weighted means can coexist with changes of several tenths of a kcal/mol at individual close contacts. At fixed anchor and force, reducing $k_\parallel$ from 30 to 10 triples only the radial term in the spring-dominated approximation. The relative contribution of radial and transverse modes depends on the sampled geometry. Comparing fits at different anchors changes both the forces and the coefficients. The normal-equation condition numbers were $1.55\times10^7$ and $3.22\times10^7$ at 1.5 and 0.5 Å respectively, so the numerical comparison is specific to these unregularized rigid fits and this baseline.

The fixed-coefficient comparison above is A versus B. The published plots and tables should keep that comparison distinct from the stiffness-aware refit (C). Both scan scripts change the coefficients after relaxation and evaluate C with displacements optimized for the previous coefficients. The headline scan also leaves the B failure count unchecked, and its summary combines the maximum B energy shift with a C displacement. Re-relax the final coefficients, verify statuses and compare explicit residuals on one energy reference before using C. A zero status in the rerun indicates the implemented local endpoint checks passed. It does not certify a global minimum. [A/B/C scan loop](../../tests/tFitREQ/scan_epair_stiffness.py#L112) · [Profile script](../../tests/tFitREQ/plot_epair_profiles.py#L130)

### 7.3 Paper claim and MD validation

The static comparison supports a narrowly framed claim. For example, “In a 1,367-geometry neutral water-dimer scan using 1.5 Å anchors and spring constants of 30 and 3 eV/Å², relaxing the sites at fixed coefficients lowered the interaction energy by 0.064 kcal/mol on weighted average. Among geometries with reference interaction energies below −2 kcal/mol, the maximum lowering was 0.203 kcal/mol.” State the corresponding whole-scan maximum if reporting maxima. The word *negligible* requires a declared tolerance and interaction regime.

Finite-temperature MD tests a different limit. In a local harmonic expansion with total displacement Hessian $A=K+H_{\rm inter}$, the site variance along eigenmode $i$ is $k_BT/\lambda_i$. For an uncoupled stiffness of 10 eV/Å² this gives 0.051 Å RMS in one mode at 300 K, even if its static displacement is zero. Also, integrating out equilibrated harmonic coordinates introduces a configuration-dependent term $(k_BT/2)\ln[\det A(q)/\det A_{\rm ref}]$ in a fixed Cartesian displacement measure, in addition to the static lowering $-F^\mathsf{T}A^{-1}F/2$. Rigid constraints can have their own mass-metric contribution. A small static energy shift alone supplies neither a force/torque bound nor a finite-temperature equivalence result. [Constraint free-energy calculations](https://pmc.ncbi.nlm.nih.gov/articles/PMC4339525/) · [Rigid and flexible equilibrium distributions](https://pmc.ncbi.nlm.nih.gov/articles/PMC4733083/)

To support constraint-free MD, compare finite springs against rigid sites with the same production anchors, parameters, charges and coefficients. First quantify energy, molecular force and torque differences on representative dimer and multi-contact snapshots. Then use a timestep-halving check and compare NVE energy drift and finite-temperature observables used in the paper. The largest stiffness-to-effective-mass ratio sets the fastest explicit mode, so the adequacy of a timestep is independent of the magnitude of the static displacement. Use the intended mass and thermostat policy for the auxiliary coordinates. No production dynamics was run in this audit.

## 8. Hook-law versus converged relaxation

The rigid-site calculation is the zero-displacement reference. In §7.2, every finite-stiffness entry already includes explicit site displacement from a Newton solve and the spring cost in the reported energy. The comparison below adds the simpler Hook-law displacement $\delta_{\rm H}=K^{-1}F(0)$, also evaluated with the full interaction at the displaced coordinates and the same spring cost. This is a static relaxation comparison at fixed real-atom geometry. The finite-temperature caveats in §7.3 concern extending the result to MD.

Overlay $E(0)$, $E(\delta_{\rm H})$, and $E(\delta_*)$ on both scan planes with identical coefficients, anchor geometry, and energy zero within each comparison. Evaluate the two questions separately. The gap $E(\delta_{\rm H})-E(\delta_*)$ tests whether one Hook-law step reproduces the converged relaxed energy at the chosen stiffness. The shifts $E(\delta_{\rm H})-E(0)$ and $E(\delta_*)-E(0)$ measure the effect of finite stiffness itself. Close agreement between the two relaxed curves can coexist with a significant shift away from the rigid curve. Report the full-scan and attractive-region gaps relative to an explicit numerical tolerance for the paper.

### 8.1 Verified figures and quantitative comparison

The new scan uses the 1.5 Å neutral FitREQ model and holds the rigid-fitted coefficients fixed. An audit rerun regenerated all 12 supplied PNGs byte-for-byte. It verified that each of the 1,367 frames maps once to the correct scan plane, distance and angle, and that the C++ and Python reference energies agree. An independent sum of the softened-distance polyGauss energy change and harmonic spring cost agreed with both displaced curves within $10^{-9}$ kcal/mol. All Newton runs passed the reported residual and endpoint curvature checks. [Displacement and energy evaluation](../../tests/tFitREQ/hooklaw_vs_newton.py#L64) · [Plot construction](../../tests/tFitREQ/hooklaw_vs_newton.py#L151)

| $(k_\parallel,k_\perp)$ [eV/Å²] | Weighted mean lowering vs rigid | Maximum lowering, $E_{\rm ref}\le -2$ | Full-scan maximum lowering | Maximum Hook-law–Newton energy gap |
|---:|---:|---:|---:|---:|
| (10, 10) | 0.0240 | 0.0677 | 0.1865 | 0.000118 |
| (1, 1) | 0.2157 | 0.5990 | 1.7999 | 0.1096 |
| (1, 0.5) | 0.3512 | 1.0342 | 3.1982 | 0.5085 |

Energies are in kcal/mol. At (10, 10), the lowering at the DFT minimum is 0.0382 kcal/mol, or 0.86% of the 4.452 kcal/mol reference well depth. Across the attractive subset, the largest pointwise lowering relative to the magnitude of the reference interaction is 3.15%. The full-scan maximum occurs in the y plane at the scan coordinate 1.55 Å and −90°, where the reference energy is +67.39 kcal/mol. At this tested stiffness, omitting finite compliance from the **static fit** is consistent with a few-percent energy tolerance in the attractive region. The softer cases show why the claim should specify the spring model. The (10, 10) pair is a tested isotropic FitREQ stiffness, and §7.1 addresses the separate FireCore production mapping.

**Suggested figure caption.** Water-dimer interaction profiles for rigid, one-step Hook-law, and Newton-relaxed sites with 1.5 Å anchors and isotropic springs of 10 eV/Å². All curves use the same coefficients. Relaxed energies include the spring cost. The angular cut uses the DFT-minimizing scan distance at each angle, and the radial cut uses the DFT minimum-energy angle for that plane. The tabulated maxima are computed over the stated sets of geometries in both planes. [Profile selection](../../tests/tFitREQ/fitreq_backend.py#L613) · [Shift plots](../../tests/tFitREQ/fitreq_backend.py#L759)
