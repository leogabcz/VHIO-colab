"""
solver.py — one per-clone maximum-likelihood solver for every mean model (block A).

    eta_ct = d_t' beta_c + offset_ct          (offset = log s_t, the depth offset)

All clones are fitted at once with a damped Newton method:
  * direction d = (-H + tau I)^{-1} g, with the eigenvalues of -H floored so d is always an ascent direction
    (plain Newton where -H is positive definite);
  * the step is scaled as a whole (direction kept) so that no coordinate moves more than `max_step`;
  * backtracking line search with the Armijo condition l(beta + a d) >= l(beta) + c a g'd, so every accepted
    step increases the likelihood;
  * convergence when the Newton decrement g'd/2 < tol and the step is small.
Parameters that run into |beta| > beta_bound are held at the bound and flagged (`boundary`). When the MLE does
not exist (e.g. a truncated clone whose counts are all 1: the likelihood rises towards mu -> 0) the likelihood
flattens and the solver may stop on a vanishing score before the bound; such clones have (near-)singular
information and are flagged by `identified = False` (information not PD, or some s.e. > se_max).

The result carries everything later stages need: beta, log-likelihood, score, Hessian, covariance,
the model rank, residual df, a convergence flag, gradient norm, iterations and boundary flags.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class FitResult:
    beta: np.ndarray          # (C, p)
    loglik: np.ndarray        # (C,)
    score: np.ndarray         # (C, p)
    hessian: np.ndarray       # (C, p, p)  d2 l / d beta d beta' at the solution (observed)
    cov: np.ndarray           # (C, p, p)  (-H)^{-1}; NaN where -H is not positive definite
    info_pd: np.ndarray       # (C,) bool, observed information positive definite at the solution
    rank: int                 # rank of the design
    n_pos: np.ndarray         # (C,) number of detected samples
    df_resid: np.ndarray      # (C,) n_pos - rank (positive-count residual df)
    converged: np.ndarray     # (C,) bool
    boundary: np.ndarray      # (C,) bool, some coefficient held at +-beta_bound
    grad_norm: np.ndarray     # (C,) max |score|
    n_iter: np.ndarray        # (C,) iterations used
    identified: np.ndarray    # (C,) bool: information PD and every s.e. < se_max (a finite, determined MLE)

    @property
    def se(self):
        return np.sqrt(np.einsum('cpp->cp', self.cov))


def _beta_grad_hess(lik, X, D, offset, phi, beta):
    eta = beta @ D.T + offset
    ll, u, hdiag, low = lik.evaluate(X, eta, phi)
    g = u @ D
    H = np.einsum('ct,tp,tq->cpq', hdiag, D, D)
    for s, v in low:
        vD = v @ D
        H = H + s[:, None, None] * vD[:, :, None] * vD[:, None, :]
    return ll, g, H


def _ascent_direction(g, H, floor=1e-8):
    vals, vecs = np.linalg.eigh(-H)                       # -H = V diag(vals) V'
    scale = np.maximum(1.0, np.abs(vals).max(1, keepdims=True))
    vals = np.maximum(vals, floor * scale)
    proj = np.einsum('cpq,cp->cq', vecs, g)               # V' g
    return np.einsum('cpq,cq->cp', vecs, proj / vals)


def initial_beta(X, D, offset):
    """Constant level from the detected counts, expressed in the design: beta0 = l_c * lstsq(D, 1)."""
    pos = X > 0
    s = np.exp(np.broadcast_to(offset, X.shape))
    lev = np.log(np.maximum((X * pos).sum(1), 0.5) / np.maximum((s * pos).sum(1), 1e-300))
    w = np.linalg.lstsq(D, np.ones(D.shape[0]), rcond=None)[0]
    return lev[:, None] * w[None, :]


def fit(lik, X, D, offset, phi, beta0=None, max_iter=100, max_step=3.0, beta_bound=30.0,
        tol=1e-12, armijo=1e-4, max_halvings=40, se_max=10.0):
    """Maximize lik over beta_c for every clone. X (C,T); D (T,p); offset (T,) or (C,T); phi scalar, (C,) per clone, or (C,T)."""
    X = np.asarray(X, float)
    D = np.atleast_2d(np.asarray(D, float))
    if D.shape[0] != X.shape[1]:
        D = D.T
    rank = np.linalg.matrix_rank(D)
    if rank < D.shape[1]:
        raise ValueError(f'design matrix is rank deficient (rank {rank} < {D.shape[1]} columns)')
    offset = np.broadcast_to(np.asarray(offset, float), X.shape)
    C, p = X.shape[0], D.shape[1]
    phi = np.asarray(phi, float)
    if phi.ndim == 1 and phi.shape[0] == C:
        phi = phi[:, None]                                 # one phi per clone
    phi = np.broadcast_to(phi, X.shape)
    beta = initial_beta(X, D, offset) if beta0 is None else np.array(beta0, float).reshape(C, p)

    ll, g, H = _beta_grad_hess(lik, X, D, offset, phi, beta)
    active = np.ones(C, bool)
    converged = np.zeros(C, bool)
    n_iter = np.zeros(C, int)
    for it in range(max_iter):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        d = _ascent_direction(g[idx], H[idx])
        big = np.abs(d).max(1, keepdims=True)
        d = d / np.maximum(1.0, big / max_step)           # whole-step scaling: direction kept
        slope = (g[idx] * d).sum(1)
        done = slope < 2 * tol                             # Newton decrement already tiny
        converged[idx[done]] = True
        keep = ~done
        idx, d, slope = idx[keep], d[keep], slope[keep]
        if idx.size == 0:
            active[:] = False
            break
        n_iter[idx] += 1
        alpha = np.ones(idx.size)
        accepted = np.zeros(idx.size, bool)
        new_beta = beta[idx].copy()
        new_ll = ll[idx].copy()
        Xi = X[idx]; oi = offset[idx]
        phi_i = phi[idx]
        for _ in range(max_halvings):
            todo = ~accepted
            if not todo.any():
                break
            cand = np.clip(beta[idx][todo] + alpha[todo, None] * d[todo], -beta_bound, beta_bound)
            lc = lik.loglik(Xi[todo], cand @ D.T + oi[todo], phi_i[todo])
            ok = np.isfinite(lc) & (lc >= ll[idx][todo] + armijo * alpha[todo] * slope[todo])
            t_idx = np.flatnonzero(todo)
            new_beta[t_idx[ok]] = cand[ok]
            new_ll[t_idx[ok]] = lc[ok]
            accepted[t_idx[ok]] = True
            alpha[t_idx[~ok]] *= 0.5
        moved = accepted
        stalled = idx[~moved]                              # no ascent possible along d: stop, judge by gradient
        active[stalled] = False
        mi = idx[moved]
        step = np.abs(new_beta[moved] - beta[mi]).max(1)
        beta[mi] = new_beta[moved]
        if mi.size:
            ll_m, g_m, H_m = _beta_grad_hess(lik, X[mi], D, offset[mi], phi[mi], beta[mi])
            ll[mi], g[mi], H[mi] = ll_m, g_m, H_m
        small = step < 1e-9
        converged[mi[small]] = True
        active[mi[small]] = False
        at_bound = (np.abs(beta[mi]) >= beta_bound - 1e-12).any(1)
        active[mi[at_bound]] = False

    grad_norm = np.abs(g).max(1)
    boundary = (np.abs(beta) >= beta_bound - 1e-12).any(1)
    converged = (converged | (grad_norm < 1e-6)) & ~boundary
    negH = -H
    info_pd = np.all(np.linalg.eigvalsh(negH) > 1e-10 * np.maximum(1, np.abs(negH).max((1, 2)))[:, None], axis=1)
    cov = np.full_like(H, np.nan)
    if info_pd.any():
        cov[info_pd] = np.linalg.inv(negH[info_pd])
    n_pos = (X > 0).sum(1)
    se = np.sqrt(np.einsum('cpp->cp', cov))
    identified = info_pd & np.all(se < se_max, axis=1) & ~boundary
    return FitResult(identified=identified, beta=beta, loglik=ll, score=g, hessian=H, cov=cov, info_pd=info_pd, rank=rank,
                     n_pos=n_pos, df_resid=n_pos - rank, converged=converged, boundary=boundary,
                     grad_norm=grad_norm, n_iter=n_iter)


def time_design(days, kind='constant', ref=None, scale=None):
    """Design matrices on centred, scaled time tau = (t - ref) / scale.

    ref defaults to the mean sampling day (intercept = level at the mid time), scale to the SD of the days.
    kind: 'constant' -> [1];  'trend' -> [1, tau];  ('step', k) -> [1, 1(t > t_k)] (split after the k-th sample).
    """
    t = np.asarray(days, float)
    ref = t.mean() if ref is None else ref
    scale = (t.std() if t.std() > 0 else 1.0) if scale is None else scale
    tau = (t - ref) / scale
    one = np.ones_like(t)
    if kind == 'constant':
        return one[:, None]
    if kind == 'trend':
        return np.column_stack([one, tau])
    if isinstance(kind, tuple) and kind[0] == 'step':
        k = int(kind[1])
        return np.column_stack([one, (np.arange(len(t)) >= k).astype(float)])
    raise ValueError(f'unknown design {kind!r}')
