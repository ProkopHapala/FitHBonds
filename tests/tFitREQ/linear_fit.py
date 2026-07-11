"""Linear solver and diagnostics for streamed epair normal equations.

Uses the C++-accumulated ATWA, ATWb, sumWB2 from pyBall.FitREQ to solve
the linear least-squares problem with optional diagonal priors and
nonnegativity constraints.
"""
import numpy as np

try:
    from scipy.optimize import nnls
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


def linear_solve(ATWA, ATWb, prior=None, rcond=None):
    """Solve (ATWA + diag(prior)) x = ATWb.

    Args:
        ATWA: (npar, npar) normal-equation matrix from C++.
        ATWb: (npar,) right-hand side.
        prior: scalar or (npar,) diagonal regularization. None => no prior.
        rcond: cutoff for pseudo-inverse (passed to np.linalg.lstsq after
               Cholesky failure).

    Returns:
        dict with keys: x, residual, rank, svals, cond, method
    """
    npar = ATWb.shape[0]
    A = ATWA.copy()
    b = ATWb.copy()
    if prior is not None:
        if np.isscalar(prior):
            A += np.eye(npar) * prior
        else:
            A += np.diag(prior)

    svals = np.linalg.svd(A, compute_uv=False)
    cond = svals[0] / svals[-1] if svals[-1] > 0 else np.inf

    method = "cholesky"
    try:
        x = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        method = "lstsq"
        x, residuals, rank, _ = np.linalg.lstsq(A, b, rcond=rcond)

    residual = float(b @ b - 2 * b @ x + x @ A @ x)
    return {
        "x": x,
        "residual": residual,
        "svals": svals,
        "cond": cond,
        "method": method,
    }


def nnls_solve(ATWA, ATWb, prior=None, max_iter=None):
    """Nonnegative least-squares solve of the normal equations.

    Solves min ||Ax - b||^2 s.t. x >= 0 by calling scipy.optimize.nnls
    on the Cholesky factor of (ATWA + prior).
    """
    if not _HAS_SCIPY:
        raise ImportError("scipy required for nnls_solve")
    npar = ATWb.shape[0]
    A = ATWA.copy()
    b = ATWb.copy()
    if prior is not None:
        if np.isscalar(prior):
            A += np.eye(npar) * prior
        else:
            A += np.diag(prior)

    L = np.linalg.cholesky(A)
    x, rnorm = nnls(L, b, maxiter=max_iter or 3 * npar)
    return {"x": x, "rnorm": rnorm}


def rss_from_normal_eqs(x, ATWA, ATWb, sumWB2, npar):
    """Compute RSS from normal-equation components.

    RSS = sumWB2 - 2 x^T ATWb + x^T ATWA x
    """
    rss = sumWB2 - 2.0 * float(x @ ATWb) + float(x @ ATWA @ x)
    return _wrap_rss(rss, sumWB2, npar)


def _wrap_rss(rss, sumWB2, npar):
    rss = max(rss, 0.0)
    rmsd = np.sqrt(rss) if rss > 0 else 0.0
    wrmsd = rmsd  # already weighted
    # AIC/BIC with npar parameters; n_eff unknown so use npar+1 as lower bound
    n_eff = npar + 1
    aic = rss + 2 * npar if rss > 0 else np.inf
    bic = rss + npar * np.log(n_eff) if rss > 0 else np.inf
    return {"rss": rss, "rmsd": rmsd, "wrmsd": wrmsd, "aic": aic, "bic": bic}


def conditioning_report(ATWA):
    """Report rank, singular values, and condition number of ATWA."""
    svals = np.linalg.svd(ATWA, compute_uv=False)
    rank = int(np.sum(svals > svals[0] * 1e-14))
    cond = svals[0] / svals[-1] if svals[-1] > 0 else np.inf
    return {
        "svals": svals,
        "rank": rank,
        "cond": cond,
        "npar": ATWA.shape[0],
        "deficient": rank < ATWA.shape[0],
    }


def solve_and_report(ATWA, ATWb, sumWB2, prior=None, bNonneg=False, rcond=None):
    """One-call convenience: solve, compute RSS, print diagnostics.

    Returns dict with all results.
    """
    npar = ATWb.shape[0]
    cond_info = conditioning_report(ATWA)

    if bNonneg:
        result = nnls_solve(ATWA, ATWb, prior=prior)
    else:
        result = linear_solve(ATWA, ATWb, prior=prior, rcond=rcond)

    rss_info = rss_from_normal_eqs(result["x"], ATWA, ATWb, sumWB2, npar)

    print(f"--- Linear solve ({'NNLS' if bNonneg else result['method']}) ---")
    print(f"  npar={npar}  rank={cond_info['rank']}  cond={cond_info['cond']:.3e}")
    if cond_info["deficient"]:
        print(f"  WARNING: rank-deficient (rank={cond_info['rank']} < npar={npar})")
    print(f"  RSS={rss_info['rss']:.6e}  RMSD={rss_info['rmsd']:.6e}")
    print(f"  x = {result['x']}")
    return {
        "x": result["x"],
        "method": result.get("method", "nnls"),
        "cond": cond_info,
        "rss": rss_info,
        "prior": prior,
    }
