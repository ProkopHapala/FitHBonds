---
type: design
title: Angular H-Bond Correction Model with Rigid-Atom Local Frames
description: Design document for the anisotropic H-bond correction using per-atom quaternions, custom angular basis functions, and linear 4-parameter fitting
tags: [design, hbond, angular, forcefield, quaternion, fitting]
---

# Angular H-Bond Correction Model

## Motivation

Traditional forcefields compute local coordinate frames on-the-fly from bonds to neighbors. This causes discontinuities when neighbor definitions switch, bonds stretch, or the system becomes reactive. Instead, we assign each atom a **rigid orientation (quaternion)** that evolves smoothly via rigid-body dynamics. In this local frame, the atom carries one or two **angular basis functions** aligned with electron pair directions or sigma holes. These are not Coulombic charges decaying as 1/r — they represent **electron cloud polarization / Fukui-like functions** (susceptibility to electrophilic or nucleophilic attack) that decay exponentially from the atom.

## Local Frame Construction

The local frame is built from **electron pair directions**, not bond directions:

- **2 epairs (H2O, CH2O)**: `z = normalize(v1+v2)` (epair bisector = H-bond acceptor axis), `x = normalize(v1-v2)` (in epair plane), `y = cross(z, x)`. Epairs lie in the xz plane.
- **1 epair (HCN, NH3)**: `z` along epair direction, `x` from a bond direction made perpendicular to z (Gram-Schmidt), `y = cross(z, x)`. Rotationally symmetric around z.
- **3 epairs → sigma hole (HCl)**: Three tetrahedral epairs are delocalized in a torus. We replace them with a single `E+` (sigma hole) placed opposite the bond. Then `z = Cl→E+`, same as 1-epair case.

At runtime, the frame is not recomputed from geometry — the quaternion carries it.

## Angular Basis Functions

Custom non-linear angular functions, evaluated in the local frame:

### `f_xz` — for H2O, CH2O (2 epairs)

```
f_xz(r) = sqrt(15/4π) * |x| * z / r²    for z > 0
         = 0                              for z ≤ 0
```

Derived from `d_xz` spherical harmonic with:
- `x → |x|` (symmetric along x — both epair lobes equivalent)
- Zeroed for `z < 0` (no backward lobe — only the acceptor direction matters)

### `f_z2` — for HCN, HCl, NH3 (1 epair / sigma hole)

```
f_z2(r) = sqrt(5/16π) * z² / r²          for z > 0
         = 0                              for z ≤ 0
```

Purely `z²/r²` (proportional to `cos²θ`), not the standard `d_z2 = (3z²-r²)/r²`. This ensures the function is **zero at z=0** (equatorial plane) and maximal along the +z axis. Zeroed for `z < 0`.

### Optional: Y² (squared angular)

Either angular function can be squared (`Y → Y²`) to sharpen the angular distribution and make it strictly non-negative.

## Full Model Expression

### General form

```
E_HB = (c1 + c2 * Y(r̂)) * ρ(|r|)
```

where:
- `Y(r̂)` = angular function (`f_xz` or `f_z2`) evaluated at the local-frame direction of the interacting partner
- `ρ(|r|)` = radial decay function
- `c1` = isotropic H-bond component (constant part)
- `c2` = anisotropic angular component

### Radial function

Two candidate radial forms:

- **Slater-type**: `ρ(r) = r^l * exp(-ζ * r)`  (l=2 for d-type)
- **Gaussian-type**: `ρ(r) = r^l * exp(-ζ * r²)`

A more flexible radial basis uses two compact-support functions:

```
f1(r) = (1 - (r/rc)²)²         for r < rc, else 0
f2(r) = f1(r)²
```

### Linearized 4-parameter form

For fitting, the bilateral form `(c1 + c2*Y) * (c3*f1 + c4*f2)` is recast as 4 independent linear parameters:

```
E_HB = a1*f1(r) + a2*Y(r̂)*f1(r) + a3*f2(r) + a4*Y(r̂)*f2(r)
```

This gives **4 fitting coefficients [a1, a2, a3, a4] per atom type**, linear in the energy — enabling standard linear least-squares fitting without nonlinear optimization.

## Pair Interaction Simplification

When two atoms interact, we do **not** combine all basis functions from both atoms. We always evaluate the **basis on one atom** at the **point (position) of the second atom**. This tremendously simplifies the potential:

```
E_HB(i,j) = Σ_α [a1_α*f1(r_ij) + a2_α*Y_α(r̂_ij)*f1(r_ij) + ...]
```

where `α` indexes the basis functions on atom `i`, and `r̂_ij` is the direction from atom `i` to atom `j` in atom `i`'s local frame. No cross-terms between atom `j`'s angular functions and atom `i`'s angular functions are needed — the angular asymmetry is captured entirely by one atom's basis evaluated at the other atom's position.

## Implementation

### Files

| File | Role |
|---|---|
| `tests/RigidAtomHfunc/vis_local_frames.py` | Local frame computation, orbital visualization (matplotlib) |
| `tests/RigidAtomHfunc/orbital_viewer.html` | Interactive WebGL viewer for all 5 molecules with c1/c2/zeta/scale/Y² controls |
| `pyBall/AtomicSystem.py` | Electron pair / sigma hole placement (`make_epair_geom`, `add_electron_pairs`) |

### Molecules and key atoms

| Molecule | Key atom | Epairs | Angular func | Frame z-axis |
|---|---|---|---|---|
| H2O | O | 2 | f_xz | Epair bisector |
| CH2O | O | 2 | f_xz | Epair bisector |
| HCN | N | 1 | f_z2 | N→epair |
| HCl | Cl | 1 (E+, sigma hole) | f_z2 | Cl→E+ |
| NH3 | N | 1 | f_z2 | N→epair |

### Visualization

- `vis_local_frames.py --save` generates PNG plots for all molecules (XY at z=1.5, XZ at y=0, YZ at x=0)
- `orbital_viewer.html` provides real-time WebGL exploration of the `(c1 + c2*Y) * ρ(r)` model with sliders

## Related Documents

- [RigidAtomHfunc.md](RigidAtomHfunc.md) — original Gemini discussion on rigid-atom H-bond concept
- [Polynominal_AOs.md](Polynominal_AOs.md) — polynomial atomic orbital basis exploration
- [doc/status.md](../status.md) — project status and known issues
