# USER

Perfect, now what we want to do - and this will be perhaps large change. We want to do linear fitting, currently @FitREQ.h is optimized for non-linear fitting computeing variationl derivatives and then running gradieitn descent, but we can as well make something like lstqq regulatized we only need to have the proper matrix dot product evaluated in C++ (not in python) and then the linear algebra can be done in python. Can you review the code of @FitREQ.h and write the theory (linear agebra) how it should be done. Note improtant chavetate is that we share parameters over atom - for example H2O have 2 hydrogen atoms and 2 electron pairs which have same parameters. There is symmetry that all atoms of the same type should have the same param, we deal with this symetry in @FitREQ.h , we should respect that otherwise we would have too many parameters. Now review the code do not write any new code yet, just notes here in chat

---

# GLM 5.2

Let me review the key parts of the code to understand the model, the parameter sharing, and the derivative structure.




Now let me look at the regularization and the `evalSamples` to understand the error function:

Now let me check the regularization:

Now let me look at the [constrain](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2297:0-2318:1) function and the [getSR2](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:82:0-89:1) function for epairs:



Now I have a thorough understanding. Here's the theory:

---

## Theory: Linear Least-Squares Fitting for MorseQ Model

### Current Model (imodel=2, [evalExampleDerivs_MorseQH2](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2049:0-2123:1))

For each sample $s$, the model energy is a sum over inter-fragment atom pairs $(i,j)$:

$$E_s^{model} = \sum_{i \in frag_1, j \in frag_2} \left[ E_0^{ij} \cdot M(r_{ij}) + \frac{Q_i Q_j}{r_{ij}} \cdot C \right]$$

where the Morse term is:

$$M(r) = (1+H_{ij})e^{-2\alpha(r-R_0)} - 2e^{-\alpha(r-R_0)}$$

and the pair parameters are **combinations of per-type parameters**:

- $R_0 = R_i + R_j$ (sum of per-type R)
- $E_0 = E_i \cdot E_j$ (product of per-type E)
- $Q = Q_i \cdot Q_j$ (product of per-type Q, but Q is per-atom from charges)
- $H = H_i \cdot H_j$ (product of per-type H)

### The Problem: Non-linearity

The model is **non-linear** in the DOFs because:
- $E_0 = E_i \cdot E_j$ — product of two fitted parameters
- $H_{ij} = H_i \cdot H_j$ — product of two fitted parameters
- $R_0 = R_i + R_j$ appears inside the exponential: $e^{-\alpha(r - R_0)}$

This is why the current code uses gradient descent with variational derivatives.

### Linearization Strategy

To make this **linear least squares**, we need to fix the non-linear parts and fit only the linear coefficients. There are two approaches:

#### Approach A: Fix R0, alpha; fit E0 and Q (per type-pair)

If we **fix** $R_0$ (from [AtomTypes.dat](cci:7://file:///home/prokop/git/FitHBonds/data/AtomTypes.dat:0:0-0:0)) and $\alpha$ (`kMorse`), then for each atom pair $(i,j)$ the Morse shape becomes a **known function of geometry only**:

$$\phi_E(r_{ij}) = (1+H_{ij})e^{-2\alpha(r_{ij}-R_0)} - 2e^{-\alpha(r_{ij}-R_0)}$$

$$\phi_Q(r_{ij}) = \frac{C}{r_{ij}}$$

But $E_0 = E_i \cdot E_j$ is still a product. To linearize, we can either:

1. **Fit per type-pair** $E_{t_i t_j}$ directly (not per-type), making $E_0$ a single parameter per type-pair. This breaks the per-type sharing but is fully linear.
2. **Fix one type's E** and fit the other (alternating least squares).
3. **Use logarithmic parametrization**: fit $\log E_i$, but then the model is non-linear in $\log E$.

#### Approach B (Recommended): Fit per type-pair parameters directly

Instead of per-type $(R_t, E_t, Q_t, H_t)$, define **per type-pair** parameters:

$$E_s^{model} = \sum_{(t_i, t_j)} \sum_{\substack{i \in frag_1, j \in frag_2 \\ type(i)=t_i, type(j)=t_j}} \left[ \epsilon_{t_i t_j} \cdot \phi_E(r_{ij}) + q_{t_i t_j} \cdot \phi_Q(r_{ij}) \right]$$

where:
- $\phi_E(r_{ij}) = (1+H_{t_i t_j})e^{-2\alpha(r-R_0)} - 2e^{-\alpha(r-R_0)}$ — **known** if $R_0$, $H$, $\alpha$ are fixed
- $\phi_Q(r_{ij}) = C / r_{ij}$ — **known**
- $\epsilon_{t_i t_j}$ = fitted well-depth for this type-pair (linear parameter)
- $q_{t_i t_j}$ = fitted charge product for this type-pair (linear parameter)

This is **fully linear** in the parameters $(\epsilon_{t_i t_j}, q_{t_i t_j})$.

### Design Matrix Construction

For $N_{samp}$ samples and $N_{par}$ parameters, build:

**Design matrix** $A \in \mathbb{R}^{N_{samp} \times N_{par}}$:

$$A_{s, p} = \sum_{\substack{i \in frag_1(s), j \in frag_2(s) \\ \text{pair matches param } p}} \phi_p(r_{ij})$$

where $\phi_p$ is the basis function for parameter $p$ (either $\phi_E$ or $\phi_Q$), and the sum is over all atom pairs in sample $s$ that match the type-pair of parameter $p$.

**Target vector** $b \in \mathbb{R}^{N_{samp}}$:

$$b_s = E_s^{ref}$$

(reference energy from QM, shifted by the same constant as current code)

### Regularized Least Squares

Solve:

$$\min_x \|Ax - b\|^2_W + \lambda \|x - x_0\|^2$$

where:
- $W = \text{diag}(w_s)$ — per-sample weights
- $\lambda$ — regularization strength (Tikhonov)
- $x_0$ — prior parameter values (from [AtomTypes.dat](cci:7://file:///home/prokop/git/FitHBonds/data/AtomTypes.dat:0:0-0:0))

Solution:

$$x = (A^T W A + \lambda I)^{-1} (A^T W b + \lambda x_0)$$

### Symmetry / Parameter Sharing

The current code shares parameters **per atom type** via `typToREQ` and `DOFtoTyp`:
- All atoms of the same type $t$ share $(R_t, E_t, Q_t, H_t)$
- DOFs map type+component to a single parameter index

For the linear approach, we have two options:

1. **Per type-pair parameters** (Approach B above): $N_{par} = 2 \times N_{typepairs}$. For H2O with types {O_3, H_O, E_h, E}, there are ~4×4/2 = 6 unique type-pairs → ~12 parameters. Simple and fully linear, but loses the factorizability of $E_0 = E_i \cdot E_j$.

2. **Per type parameters with fixed R0** (Approach A variant): Fix $R_0 = R_i + R_j$ from [AtomTypes.dat](cci:7://file:///home/prokop/git/FitHBonds/data/AtomTypes.dat:0:0-0:0). Then $E_0 = E_i \cdot E_j$ is still non-linear. Could use **alternating least squares**: fix all $E_j$ except one type, solve linear for that type's $E$, iterate. This preserves per-type sharing.

### What C++ Should Compute

The C++ code should, for each sample $s$ and each parameter $p$, compute:

$$A_{s,p} = \frac{\partial E_s^{model}}{\partial x_p} \bigg|_{\text{fixed } R_0, \alpha, H}$$

These are exactly the **variational derivatives** already computed! Looking at the code:

- `dE_dE0 = e2p - 2*e` → derivative w.r.t. $E_0$ → this is $\phi_E(r)$
- `dE_dQ = C/r$` → derivative w.r.t. $Q$ → this is $\phi_Q(r)$

The [acumDerivs](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1359:0-1376:1) function already sums these per-type via `typToREQ`. So the **existing derivative infrastructure** can be reused — we just need to accumulate $A_{s,p}$ instead of $fDOFs$.

Specifically, for each sample $s$:
1. Evaluate all pair interactions (with fixed $R_0$, $\alpha$, $H$)
2. For each pair $(i,j)$, compute $\phi_E(r_{ij})$ and $\phi_Q(r_{ij})$
3. Accumulate into $A_{s,p}$ via the `typToREQ` mapping (same as [acumDerivs](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1359:0-1376:1) but without the $2 \cdot dE \cdot w$ factor)

### Epairs / Short-Range Correction

For `imodel=5` ([evalExampleDerivs_MorseQ_SR](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1794:0-1898:1)), epair interactions use [getSR2](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:82:0-89:1):

$$E_{SR} = H_{ij} \cdot \exp\left(-(r/w)^2\right)$$

where $w = R_{epair\_type}$. This is **linear in $H_{ij}$** if $w$ is fixed. So $H$ can also be a linear parameter:

$$\phi_H(r, w) = \exp\left(-(r/w)^2\right)$$

### Summary of Linear Parameters

| Parameter | Basis function | Linear? | Notes |
|-----------|---------------|---------|-------|
| $E_t$ (well depth) | $\phi_E = M(r; R_0, \alpha)$ | Only if $R_0$ fixed and per-type-pair | Product $E_i \cdot E_j$ is non-linear per-type |
| $Q_t$ (charge) | $\phi_Q = C/r$ | Yes, per-type-pair | Product $Q_i \cdot Q_j$ same issue |
| $H_t$ (H-bond) | $\phi_H = \exp(-(r/w)^2)$ | Yes, per-type-pair | Product $H_i \cdot H_j$ same issue |
| $R_t$ (equilibrium distance) | — | **No** — inside exponential | Must be fixed or iterated |

### Recommended Path

**Phase 1 (simplest, fully linear):** Fix $R_0$, $\alpha$, $H$ from [AtomTypes.dat](cci:7://file:///home/prokop/git/FitHBonds/data/AtomTypes.dat:0:0-0:0). Fit per type-pair $\epsilon_{t_i t_j}$ and $q_{t_i t_j}$ via ordinary least squares. C++ computes the design matrix $A$; Python solves the normal equations.

**Phase 2 (recover per-type):** Use alternating least squares or SVD to factorize type-pair parameters back into per-type parameters: $E_{t_i t_j} \approx E_{t_i} \cdot E_{t_j}$.

**Phase 3 (iterative R0):** Once $E$ and $Q$ are fitted, do a 1D non-linear optimization over $R_0$ (or per-type $R_t$) and re-solve the linear part. Iterate.

### C++ Function Needed

A function like `buildDesignMatrix(double* A, int nsamp, int npar)` that:
1. For each sample, evaluates all pair interactions with **fixed** $R_0$, $\alpha$, $H$
2. Accumulates $\phi_E$, $\phi_Q$, $\phi_H$ per type-pair (or per DOF) into row $s$ of matrix $A$
3. Returns $A$ as a flat `(nsamp × npar)` array

This reuses the existing pair-loop structure but writes to a matrix instead of accumulating gradient forces.

---


# USER

Aha, I was thinking we have different exacution path where we have function paointers resp lalbda-function so we can easyly change our basis. 

What I want in this linear fit
1) Fit Morse potential on the atoms, but Morse potential can be expresset as A*exp(-2*b*r)  - 2*B*exp(-b*r), so in principele   A*e*e-2*B*e where w=exp(-b*r), so A,B are fitting coefs for linear fit, then we have some functions on e-pairs

there we want to use maybe a bit more righ basis, lets have cutof which is fixed and then cutoff function which is e.g. fc1= smoothstep or fc2 = (1-(r/rc)^2)^2 and then we can somethin within this envelope, for expple fc2^2, or smoothstep^2 (basically have something more shapr), or also function fc*Lorenc(r,w), where lorenz(r,w) = 1/( w*w + r*r )
 
in our GUI we should have separate panel where we plot selecte functions both for atoms (Morse, Clamped Coulomb) and for e-apirs (this short range function which I suggets)

figure out what is already implemetned and how to impement eventually with ease (minimal perturbation of exsiting code)

---

# GLM 5.2

Let me review the existing function pointer infrastructure and the model variants.


Now let me check the SR (short-range epair) variants and the [getSR](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:68:0-80:1)/[getSR2](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:82:0-89:1) functions:

Now let me check the [evalExampleDerivs_LJQH2_SR](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1621:0-1709:1) and [evalExampleDerivs_LJr8QH2_SR](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1711:0-1792:1) to understand the SR variants:

Now let me check the `LJr8` variant and the `R4blob`/`R8func` cutoff functions:
Here's my analysis of what's implemented and how to implement the linear fitting with minimal perturbation.

---

## What's Already Implemented

### Function pointer / template infrastructure

`@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2143` has a **template function** [evalExampleDerivs<Func>](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2142:0-2181:1) that accepts a callable `func(r, R0, E0, Q, H, dEdREQH)`. This is used by `imodel=0` with [funcVar_LJQH2](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2125:0-2140:1). The other models (imodel=1–6) are hardcoded variants. **This template is the key extension point** — we can add new lambda functions for the linear basis without writing new eval loops.

### Morse potential decomposition

The current Morse form at `@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2089-2095`:

```
e  = exp(-alpha * (r - R0))
E  = E0 * ((1+H)*e² - 2*e)
```

Expanding `e = exp(-alpha*r) * exp(alpha*R0)`:

```
E = E0*(1+H)*exp(2*alpha*R0) * exp(-2*alpha*r)  -  2*E0*exp(alpha*R0) * exp(-alpha*r)
  =       A * exp(-2*alpha*r)                   -        B * exp(-alpha*r)
```

where `A = E0*(1+H)*exp(2*alpha*R0)` and `B = 2*E0*exp(alpha*R0)`. If we **fix `alpha` and `R0`**, then `exp(-2*alpha*r)` and `exp(-alpha*r)` are **known basis functions of geometry only**, and `A`, `B` become **linear fitting coefficients**.

### Epair short-range functions

[getSR2](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:82:0-89:1) at `@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:83`:

```
E_SR = H * exp(-(r/w)²)
```

This is **already linear in H** if `w` is fixed. The width `w` comes from `REQi.x` (the R parameter of the epair type).

### Cutoff functions already available

`@/home/prokop/git/FitHBonds/cpp/math/Forces.h:54-93`:
- [smoothstep_up(x, xmin, xmax)](cci:1://file:///home/prokop/git/FitHBonds/cpp/math/Forces.h:53:0-58:1) — classic smoothstep
- [smoothstep_down(x, xmin, xmax)](cci:1://file:///home/prokop/git/FitHBonds/cpp/math/Forces.h:60:0-65:1) — descending smoothstep
- [R4blob(r2)](cci:1://file:///home/prokop/git/FitHBonds/cpp/math/Forces.h:67:0-67:51) = `(1-r2)²` — simplest cutoff, depends on r² only
- [R8func(r2, R, Rnod)](cci:1://file:///home/prokop/git/FitHBonds/cpp/math/Forces.h:69:0-80:1) — C¹-continuous smoothstep using r²
- [R8down(r2, R, Rnod)](cci:1://file:///home/prokop/git/FitHBonds/cpp/math/Forces.h:82:0-93:1) — descending version

### Existing model variants

| imodel | Function | Atom-atom | Epair |
|--------|----------|-----------|-------|
| 0 | [funcVar_LJQH2](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2125:0-2140:1) (template) | LJ(12-6) + Q | same |
| 1 | [evalExampleDerivs_LJQH2](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1960:0-2031:1) | LJ(12-6) + Q | same |
| 2 | [evalExampleDerivs_MorseQH2](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2049:0-2123:1) | Morse + Q | same |
| 3 | [evalExampleDerivs_LJQH2_SR](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1621:0-1709:1) | LJ(12-6) + Q | [getSR2](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:82:0-89:1) |
| 4 | [evalExampleDerivs_LJQr8H2](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1900:0-1958:1) | LJ+r⁸ + Q | same |
| 5 | [evalExampleDerivs_MorseQ_SR](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1794:0-1898:1) | Morse + Q | [getSR2](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:82:0-89:1) |
| 6 | [evalExampleDerivs_LJr8QH2_SR](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1711:0-1792:1) | LJ+r⁸ + Q | [getSR2](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:82:0-89:1) |

### Parameter sharing via `typToREQ` / `DOFtoTyp`

`@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:900-906`: [DOFsToTypes](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:899:0-906:1) maps DOF index → (type, component). [acumDerivs](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1359:0-1376:1) at `:1361` sums per-atom derivatives back into per-DOF gradients via `typToREQ`. **This same machinery can accumulate basis function values into a design matrix row.**

---

## Proposed Implementation

### 1. Linear basis functions for atoms (Morse)

Define basis functions that are **pure functions of geometry** (given fixed `alpha`, `R0`):

```cpp
// Basis function 1: exp(-2*alpha*r)   → coefficient A
// Basis function 2: exp(-alpha*r)     → coefficient B  
// Basis function 3: Coulomb C/r       → coefficient Q (clamped)
```

For the Coulomb, we can add a clamped version using a cutoff:
```cpp
// Clamped Coulomb: (C/r) * fc(r, rc)
// where fc = smoothstep_down(r, rc_inner, rc) or R4blob((r/rc)²)
```

### 2. Linear basis functions for epairs

With fixed `w` (epair R from AtomTypes) and fixed cutoff `rc`:

| Basis | Formula | Envelope |
|-------|---------|----------|
| `fc1*H` | [smoothstep_down(r, 0, rc) * H](cci:1://file:///home/prokop/git/FitHBonds/cpp/math/Forces.h:60:0-65:1) | smoothstep |
| `fc2*H` | `(1-(r/rc)²)² * H` | R4blob |
| `fc1²*H` | `smoothstep_down² * H` | sharper smoothstep |
| `fc2*Lorentz` | `(1-(r/rc)²)² * H / (w² + r²)` | R4blob × Lorentzian |

All **linear in H** (the fitting coefficient).

### 3. New C++ function: `buildDesignMatrix`

Following the template pattern, add a function that:
- Loops over samples and atom pairs (same as [evalSample](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1023:0-1082:1))
- For each pair, evaluates the **basis functions** (not the full energy)
- Accumulates basis values into a matrix row `A[s, p]` via `typToREQ` mapping
- Returns `A` as flat `(nsamp × npar)` array

The key insight: **the pair loop structure is identical** to [evalExampleDerivs](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2142:0-2181:1). The only difference is:
- Instead of computing `E = E0 * dE_dE0 + Q * dE_dQ`, we compute `phi_k(r)` for each basis function `k`
- Instead of accumulating into `fDOFs` (gradient), we accumulate into `A[s,:]` (design matrix row)

### 4. Parameter mapping for linear fit

For the linear Morse fit, the "DOFs" become:
- **Per type-pair** `(t_i, t_j)`: coefficients `A_{t_i,t_j}`, `B_{t_i,t_j}` (Morse repulsive + attractive)
- **Per type-pair**: `Q_{t_i,t_j}` (Coulomb, if charges not fixed)
- **Per type-pair for epairs**: `H_{t_i,t_j}` (short-range coefficient)

This differs from the current per-type scheme. We need a new mapping: `pairDOFtoTyp` that maps DOF index → (type_i, type_j, basis_function_index).

**Minimal perturbation approach**: Keep the existing `typToREQ` for non-linear fitting. Add a parallel `pairToDOF` mapping for linear fitting. The `buildDesignMatrix` function uses `pairToDOF` instead of `typToREQ`.

### 5. Python-side linear algebra

Once C++ returns the design matrix `A` (shape `nsamp × npar`):

```python
# Regularized least squares: x = (AᵀWA + λI)⁻¹ AᵀWb
ATWA = A.T @ (W[:, None] * A)
ATWb = A.T @ (W * b_ref)
x = np.linalg.solve(ATWA + lam * I, ATWb)
```

### 6. GUI function preview panel

Add a small panel with a `PlotWidget` that plots the selected basis functions:
- **Atom functions**: `exp(-2*alpha*r)`, `exp(-alpha*r)`, `C/r * fc(r)`, and the reconstructed Morse `A*e² - B*e`
- **Epair functions**: `fc1`, `fc2`, `fc1²`, `fc2*Lorentz` — all vs `r`
- Combo box to select which function to preview
- Sliders/spinboxes for `alpha`, `R0`, `rc`, `w` to see effect in real-time

### Implementation order (minimal perturbation)

1. **Add basis function lambdas** in [FitREQ.h](cci:7://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:0:0-0:0) (next to [funcVar_LJQH2](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2125:0-2140:1)) — pure functions of `r` with fixed params
2. **Add `buildDesignMatrix`** — new function, reuses existing pair loop + `typToREQ`/`pairToDOF` mapping
3. **Add C++ binding** in [FitREQ_lib.cpp](cci:7://file:///home/prokop/git/FitHBonds/cpp/libs/FitREQ_lib.cpp:0:0-0:0) + [FitREQ.py](cci:7://file:///home/prokop/git/FitHBonds/pyBall/FitREQ.py:0:0-0:0) — `getDesignMatrix(A, nsamp, npar)`
4. **Add Python linear solve** in [gui_fitreq_pg.py](cci:7://file:///home/prokop/git/FitHBonds/tests/tFitREQ/gui_fitreq_pg.py:0:0-0:0) — call `getDesignMatrix`, solve with numpy
5. **Add function preview panel** in GUI — pure Python plotting, no C++ changes
6. **Add type-pair DOF mapping** — new `pairToDOF` structure in C++, loaded from an extended DOF file format

Steps 1–2 are the core C++ changes. Steps 3–4 are the Python interface. Step 5 is independent UI work. Step 6 is needed only when we want per-type-pair (not per-type) parameters.

Want me to start implementing any of these steps?