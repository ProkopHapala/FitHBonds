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



---

# USER

OK, this is much better plan, however, I do not like to have such one monolith like 
buildNormalEqs

the inner loop processing one sample should be in spearte function, and it should use different basis function as template arguments so we can easily exchange different basis without rewriting whole code. 
look on current strucutre of @FitREQ.h , it already does this to some degree or maybe rather 
/home/prokop/git/FireCore-fitREQH/cpp/common/molecular/FitREQ.h

we should take notes how it is done and do it similarly because it is nice, or you do not like it ? 


---

# GLM 5.2

Let me look at the FireCore-fitREQH version to understand the template pattern you prefer.

Now let me find the template-based eval functions in the FireCore version:

Now I see both patterns clearly. Here are the updated notes.

---

# Revised Architecture: Template-Based, Modular

## What the FireCore version does

The FireCore [evalEnergyDerivs](cci:1://file:///home/prokop/git/FireCore-fitREQH/cpp/common/molecular/FitREQ.h:1229:0-1409:1) `@/home/prokop/git/FireCore-fitREQH/cpp/common/molecular/FitREQ.h:1231` uses **runtime switches** (`ivdW`, `iCoul`, `iHbond`, `iEpairs`) to select potential forms within a single pair loop. It factors the pair interaction into common intermediates `fA`, `fR`, `fH1`, `fH2`, `fR0` and then computes energy + derivatives generically.

The FitHBonds version `@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2143` already has a **template pattern**:
```cpp
template <typename Func>
double evalExampleDerivs( Func func, ... ) { ... func(r, R0, E0, Q, H, fREQH); ... }
```
with [funcVar_LJQH2](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2125:0-2140:1) as a free function `@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2127`.

## Proposed structure for linear fitting

Follow the same pattern — **separate per-sample function, template on basis functor**:

### 1. Basis functor (free function or struct)

```cpp
// Example: Morse + Coulomb atom basis (3 coefficients per type-pair)
struct Basis_MorseCoulomb {
    static const int nAtom = 3;  // 3 atom basis functions per type-pair
    static const int nEpair = 1; // 1 epair basis function per type-pair
    double alpha;
    
    Basis_MorseCoulomb(double alpha_) : alpha(alpha_) {}
    
    // Atom-atom pair: write basis values into phi[col..col+nAtom-1]
    inline void evalAtom(double r, double R0, double H, double* phi, int col) const {
        phi[col+0] += exp(-2.0*alpha*r);    // Morse repulsive
        phi[col+1] += exp(-alpha*r);         // Morse attractive  
        phi[col+2] += COULOMB_CONST / r;     // Coulomb (or damp_coulomb)
    }
    
    // Epair-atom pair: write basis values into phi[col..col+nEpair-1]
    inline void evalEpair(double r, double w, double* phi, int col) const {
        double u = r / w;
        phi[col+0] += exp(-u*u);  // Gaussian epair
    }
};
```

### 2. Per-sample function (template, separate from accumulation)

```cpp
template <typename Basis>
void evalSamplePhi(int isamp, const Basis& basis, double* phi, 
                   int npar, bool bFitAtoms, bool bFitEpairs) const {
    Atoms* atoms = samples[isamp];
    const AddedData* adata = (AddedData*)atoms->userData;
    
    for(int k=0; k<npar; k++) phi[k] = 0.0;
    
    alignas(32) double Qs[atoms->natoms];
    alignas(32) Vec3d  apos[atoms->natoms];
    fillTempArrays(atoms, apos, Qs);  // reuse existing
    
    int nj = atoms->n0, j0 = 0;
    int ni = atoms->natoms - atoms->n0, i0 = atoms->n0;
    
    for(int ii=0; ii<ni; ii++){
        const int i = i0+ii;
        const int ih = adata->host[i];
        const bool bEpi = ih >= 0;
        const Vec3d& pi = apos[i];
        const int ti = atoms->atypes[i];
        const Quat4d& REQi = typeREQs[ti];
        
        for(int jj=0; jj<nj; jj++){
            const int j = j0+jj;
            const int jh = adata->host[j];
            const bool bEpj = jh >= 0;
            const Vec3d dij = apos[j] - pi;
            const double r = dij.norm();
            const int tj = atoms->atypes[j];
            const Quat4d& REQj = typeREQs[tj];
            
            if(bEpi || bEpj){
                if(bFitEpairs){
                    int col = pairColMap[ti*ntype + tj] + Basis::nAtom;
                    if(col >= 0){
                        double w = bEpi ? REQi.x : REQj.x;
                        basis.evalEpair(r, w, phi, col);
                    }
                }
            } else {
                if(bFitAtoms){
                    int col = pairColMap[ti*ntype + tj];
                    if(col >= 0){
                        double R0 = REQi.x + REQj.x;
                        double H = REQi.w * REQj.w;
                        basis.evalAtom(r, R0, H, phi, col);
                    }
                }
            }
        }
    }
}
```

### 3. Outer accumulation loop (small, generic)

```cpp
template <typename Basis>
void buildNormalEqs(double* ATWA, double* ATWb, int npar,
                    bool bFitAtoms, bool bFitEpairs,
                    const Basis& basis) {
    for(int i=0; i<npar*npar; i++) ATWA[i] = 0.0;
    for(int i=0; i<npar; i++) ATWb[i] = 0.0;
    
    double phi[npar];
    int nsamp = samples.size();
    
    for(int isamp=0; isamp<nsamp; isamp++){
        double wi = weights ? weights[isamp] : 1.0;
        double Eref = samples[isamp]->Energy;
        
        evalSamplePhi(isamp, basis, phi, npar, bFitAtoms, bFitEpairs);
        
        // ATWA += wi * phi ⊗ phi
        // ATWb += wi * phi * Eref
        for(int p=0; p<npar; p++){
            double wp = wi * phi[p];
            ATWb[p] += wp * Eref;
            for(int q=0; q<npar; q++){
                ATWA[p*npar + q] += wp * phi[q];
            }
        }
    }
}
```

### 4. Convenience wrapper

```cpp
void buildNormalEqs_MorseCoulomb(double* ATWA, double* ATWb, int npar,
                                  bool bFitAtoms, bool bFitEpairs){
    Basis_MorseCoulomb basis(kMorse);
    buildNormalEqs(ATWA, ATWb, npar, bFitAtoms, bFitEpairs, basis);
}
```

## Why this is nice

- **`evalSamplePhi`** mirrors [evalSample](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1023:0-1082:1) / [evalExampleDerivs<Func>](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2142:0-2181:1) — same pair loop, just writes basis values instead of energy+derivatives
- **Basis is a template arg** — swap `Basis_MorseCoulomb` for `Basis_LJ_Coulomb` or `Basis_R4blob_Lorentz` without touching the loop
- **`buildNormalEqs`** mirrors [evalSamples_noOmp](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1241:0-1268:1) — outer loop over samples, accumulation into output arrays
- **No design matrix** — only `phi[npar]` (~40 doubles) per sample, `ATWA[npar²]` (~12.8KB) total
- **Separate fits** — `bFitAtoms` / `bFitEpairs` flags control which basis columns are populated. For "fit epairs only", subtract fixed atom energy from `Eref` first (using existing [evalSample](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1023:0-1082:1))

## Comparison with existing code

| Existing | New linear fit |
|---|---|
| [evalSample()](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1023:0-1082:1) → [evalExampleDerivs_MorseQ_SR()](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1794:0-1898:1) | `evalSamplePhi<Basis>()` |
| `fREQs[natoms]` (per-atom derivatives) | `phi[npar]` (per-type-pair basis values) |
| [acumDerivs()](cci:1://file:///home/prokop/git/FireCore-fitREQH/cpp/common/molecular/FitREQ.h:1766:0-1786:1) (atom→type→DOF mapping) | `pairColMap[ti*ntype+tj]` (type-pair→column) |
| [evalSampleError()](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1161:0-1206:1) (accumulate fDOFs) | `buildNormalEqs()` (accumulate ATWA, ATWb) |
| [funcVar_LJQH2](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:2125:0-2140:1) free function | `Basis_MorseCoulomb` struct with `evalAtom`/`evalEpair` |

## What to implement (in order)

1. **`pairColMap`** — flat `int[ntype*ntype]`, maps type-pair → column offset. Built from fit config. Symmetric.
2. **Basis structs** — `Basis_MorseCoulomb`, `Basis_R4blobLorentz`, etc. Each with `static const int nAtom`, `nEpair` and `evalAtom()`, `evalEpair()` methods
3. **`evalSamplePhi<Basis>()`** — template function, reuses [fillTempArrays](cci:1://file:///home/prokop/git/FireCore-fitREQH/cpp/common/molecular/FitREQ.h:1164:0-1210:1) + pair loop
4. **`buildNormalEqs<Basis>()`** — template function, outer loop + accumulation
5. **C++ binding** — expose `buildNormalEqs_MorseCoulomb(ATWA, ATWb, npar, bFitAtoms, bFitEpairs)`
6. **Python solve** — `np.linalg.solve(ATWA + λI, ATWb)` — 3 lines

Shall I implement this?

---

# USER

now look on this plan @linear_fitting_plan.md you are more clever model, try to scrutinize it, criticize, suggest improvement, and eventually ask me questions which have to be clarified (desing decisions)

---

# GPT 5.6 Tera

The modular template direction is right. The plan has several **important correctness gaps** before implementation.

## Critical corrections

- **[Column layout collision]** `pairColMap` has only one offset per pair, but both `evalAtom()` and `evalEpair()` write starting at that same offset. The proposed epair columns therefore overwrite atom columns. This affects the proposed code at `@/home/prokop/git/FitHBonds/doc/plans/linear_fitting_plan.md:170-185`.

  Use a per-pair descriptor instead:
  ```cpp
  struct PairFit {
      int atomCol  = -1;
      int epairCol = -1;
      int atomMask = 0;
      int epairMask = 0;
  };
  std::vector<PairFit> pairFits;  // [ntype*ntype]
  ```
  This also lets a pair fit atoms-only, epairs-only, or a selected subset of basis functions.

- **[Wrong energy model for epairs]** Current [evalExampleDerivs_MorseQ_SR()](cci:1://file:///home/prokop/git/FireCore-fitREQH/cpp/common/molecular/FitREQ.h:2346:0-2459:1) evaluates Coulomb **before** branching on atom vs epair, so atom–epair pairs receive Coulomb plus SR energy (`Eij` starts as `Eel`) at `@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1827-1845`. The plan currently places the Coulomb basis only in `evalAtom()`, so it silently removes atom–epair electrostatics.

  We must explicitly decide whether the linear model:
  1. reproduces the current model, including Coulomb for atom–epair pairs, or
  2. deliberately defines a new interaction model where epairs only have SR terms.

- **[Fitted charges invalidate linearity]** [fillTempArrays()](cci:1://file:///home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:953:0-1021:1) changes epair and host charges according to fitted charge DOFs, including `Qs[iX] -= Qep` at `@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1000-1003`. If `Qep` or host `Q` is fitted, the Coulomb energy contains products of fitted quantities; it is not linear in the proposed coefficients.

  The first linear implementation should state one invariant:
  - **Freeze all charges**, including epair charge transfer, while fitting pair coefficients.

  If charges must be fit later, use alternating/block-coordinate fits or a separate nonlinear step.

- **[Independent Morse A/B coefficients do not map back exactly]** The plan proposes independently fitting:
  \[
  A_{ij}e^{-2\alpha r} - B_{ij}e^{-\alpha r}
  \]
  but the current model imposes:
  \[
  A_{ij}=(1+H_{ij})E_iE_j e^{2\alpha(R_i+R_j)}, \quad
  B_{ij}=2E_iE_j e^{\alpha(R_i+R_j)}
  \]
  Thus `A` and `B` are constrained. Fitting them freely is a valid flexible **pair-potential model**, but it cannot in general be converted back exactly to the current per-type Morse parameters.

  The plan’s “average two estimates” step at `@/home/prokop/git/FitHBonds/doc/plans/linear_fitting_plan.md:414-422` is therefore not a sound reconstruction method.

- **[H breaks rank-1 factorization]** With the current gate and Morse correction:
  \[
  A_{ij}\propto (1+H_iH_j)E_iE_j
  \]
  so `A` is not rank one in general. The sign gate itself is fixed in the current evaluation at `@/home/prokop/git/FitHBonds/cpp/molecular/FitREQ.h:1823-1825`, but it still makes direct SVD back-projection invalid for arbitrary fitted pair coefficients.

- **[Plan must choose parameterization]** There are two legitimate but distinct projects:
  - **Pair-table model:** Fit independent pair coefficients. No SVD, no conversion to `typeREQs`, no current mixing rule.
  - **Per-type model:** Enforce the mixing rule. This is nonlinear in per-type `E` and `Q`, though linear pair-coefficient fits can be used as an initialization/target.

  The plan currently mixes these two models.

## Numerical and API improvements

- **[Use C++-owned dimensions]** Do not accept `npar` as an unconstrained Python input. C++ owns the configured pair map and must expose `nPairCols`; verify `npar == nPairCols` and fail loudly otherwise. This avoids C++ writing beyond Python buffers.

- **[Normal-equation conditioning]** Forming `AᵀWA` squares the condition number. Direct accumulation is still the correct memory design, but Python should:
  - symmetrize `ATWA`;
  - inspect its diagonal/eigenvalues or condition number;
  - scale parameters/basis columns using `diag(ATWA)`;
  - use `np.linalg.solve` only after positive-definiteness is verified;
  - fail loudly on rank deficiency rather than hiding it with arbitrary `λ`.

- **[Regularization must be coefficient-aware]** A single scalar `λ` has inconsistent units across:
  - `exp(-2αr)`,
  - `exp(-αr)`,
  - Coulomb basis,
  - Gaussian / R4blob epair bases.

  Prefer a diagonal regularizer:
  \[
  (A^TWA + \operatorname{diag}(\lambda_p))x =
  A^TWb + \operatorname{diag}(\lambda_p)x_{0,p}
  \]
  with per-column prior `x0[p]` and strength `λ[p]`.

- **[Weights need a defined convention]** The current nonlinear path uses sample weights and `invWsum` in [evalSampleError()](cci:1://file:///home/prokop/git/FireCore-fitREQH/cpp/common/molecular/FitREQ.h:1558:0-1612:1) at `@/home/prokop/git/FireCore-fitREQH/cpp/common/molecular/FitREQ.h:1560-1612`. The linear path needs one clear objective:
  \[
  \min_x \sum_s w_s(\phi_s\cdot x-b_s)^2
  \]
  requiring finite, nonnegative `w_s`. Current handling of negative weights should not be inherited accidentally.

- **[Avoid variable-length C++ arrays]** `double phi[npar]` is a GNU extension, not standard C++. Since this is called per sample, allocate a reusable `std::vector<double>` once in the outer function and pass `phi.data()` to `evalSamplePhi()`.

- **[Parallel design belongs in the plan]** OpenMP cannot update shared `ATWA` directly. The clean structure is:
  - `evalSamplePhi<Basis>()`: computes one `phi`;
  - `accumNormalEqs(phi, Eref, w, ...)`: accumulates one sample;
  - `buildNormalEqs<Basis>()`: serial outer loop initially;
  - later: thread-local `ATWA`, `ATWb`, `sumWB2`, then one deterministic reduction.

  This preserves the non-monolithic design you asked for and avoids atomics.

- **[Include `sumWB2`]** C++ should also accumulate:
  \[
  b^TWb=\sum_s w_sb_s^2
  \]
  Then Python can compute training residual exactly without storing `A`:
  \[
  \mathrm{RSS}=x^T(A^TWA)x -2x^T(A^TWb)+b^TWb
  \]
  Return sample count and effective weight sum too.

- **[Sequential atom/epair fitting]** The proposed “evaluate current [evalSample()](cci:1://file:///home/prokop/git/FireCore-fitREQH/cpp/common/molecular/FitREQ.h:1411:0-1479:1) and subtract it” is unsafe because [evalSample()](cci:1://file:///home/prokop/git/FireCore-fitREQH/cpp/common/molecular/FitREQ.h:1411:0-1479:1) includes all active terms. Instead make the basis evaluator accept fixed coefficients:
  \[
  b_s^\mathrm{res}=E_s^\mathrm{ref}-\phi_s^\mathrm{fixed}\cdot x^\mathrm{fixed}
  \]
  Compute this while processing the same sample. This preserves the no-design-matrix requirement.

## Missing verification plan

This is essential before GUI work.

- **[Basis parity test]** For fixed charges, fixed `R`, fixed `H`, and a known set of pair coefficients, verify:
  \[
  E_\mathrm{linear}=\phi\cdot x
  \]
  against a direct scalar evaluator pair-by-pair and sample-by-sample.

- **[Normal-equation parity test]** For a tiny dataset only, explicitly build `A` in Python test code and compare its `A.T @ W @ A` and `A.T @ W @ b` to the C++ streamed result. The production code never stores `A`.

- **[Mapping test]** Verify pair symmetry and that atom and epair columns are distinct for every enabled pair.

- **[Regression test]** Use an existing small dataset under `@/home/prokop/git/FitHBonds/tests/tFitREQ` and compare the streamed fit’s reconstructed energies and RSS against the test reference.

- **[Cross-validation split]** Normal equations alone give training RSS, not generalization. C++ should accept a sample mask or separate train/validation weight arrays if transferability is a goal.

# Design decisions to clarify

1. **Primary fitted model**
   - Do you want **independent type-pair coefficients** as the final force-field parameters?
   - Or do you require results to become valid per-type `REQH` parameters in `typeREQs`?

   These cannot both be exact with freely fitted `A_{ij}`, `B_{ij}`, and `Q_{ij}`.

2. **Charge policy**
   - Should the first linear fit freeze all current charges, including epair/host charge transfer?
   - Or is fitting charges a required first-stage feature?

3. **Epair electrostatics**
   - Should atom–epair Coulomb be retained exactly as in [evalExampleDerivs_MorseQ_SR()](cci:1://file:///home/prokop/git/FireCore-fitREQH/cpp/common/molecular/FitREQ.h:2346:0-2459:1)?
   - Or intentionally omitted from the new linear model?

4. **Coefficient constraints**
   - Should atom pair Morse terms fit independent `A_{ij}` and `B_{ij}`?
   - Or should we enforce the fixed-shape ratio implied by fixed `R0`, `H`, and one pair amplitude `E_{ij}`? The latter yields fewer parameters and a directly interpretable Morse term.

5. **Pair selection**
   - Should the first implementation automatically discover type pairs present in samples?
   - Or require an explicit human-maintained pair-fit config from the start?

6. **Initial scope**
   - Should phase one be **serial C++ + Python solve + tests only**, with GUI and OpenMP deferred?
   - Or is GUI integration required in the first usable version?

The plan should be revised around answers to items 1–4 before code starts.