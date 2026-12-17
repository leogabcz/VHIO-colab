"""
dispersion.py — the NB size phi estimated from (donor) clones, block D.

Model. For clone c, eta_ct = d_t' beta_c + log s_t (solver.fit), with a clone likelihood l_c(beta_c; phi).

Which likelihood for phi (`phi_likelihood`).
    'conditional' (default)  the positive counts given the detection pattern, i.e. the truncated-NB part.
                  It is the exact likelihood of the counts given which samples detected the clone under
                  BOTH the truncated and the hurdle model, and it does not involve (a, b) or the k_min
                  selection (which acts on the pattern only). The detection model only loses the (small)
                  information the zeros carry about the level, a nuisance parameter here.
    'full'        counts + detection + selection term (the hurdle likelihood), for comparison.

Profile and adjustment (`adjust`). For a given phi every clone is refitted, beta_c = beta_c(phi):
    'none'   l_c^P(phi)  = l_c(beta_c(phi); phi)
    'cr'     l_c^P - 1/2 log det I_c,   I_c = -d2 l_c / d beta d beta' (observed, at beta_c(phi))
    'orth'   (default) Cox-Reid in an orthogonal parametrization of the level:
             l_c^P - 1/2 log det I_c + log |d lambda_c / d beta_c|
Cox-Reid's adjustment assumes the nuisance parameter is orthogonal to phi. log mu is orthogonal to phi
for the plain NB, but not for the truncated NB: P0 couples them, and at low counts plain 'cr' then
under-estimates phi badly (simulation: phi = 2 estimated as 0.05-0.7 for clones with m < 5).
For a family that is exponential in theta at fixed phi (the truncated NB is: theta = log(mu/(mu+phi)))
the mean-value parameter E[X] is orthogonal to phi. So lambda = log sum_{t detected} tau_ct with
tau = E[X | X > 0] = mu / (1 - P0), and
    d lambda / d beta = sum_t tau_t (1 + r_t A_t) / sum_t tau_t,   r = P0/(1-P0), A = d log P0 / d eta
(counts.py notation). 'orth' is implemented for a one-column design (the null used for phi).
In simulation (T = 3-5, phi 0.7-5) 'orth' + 'conditional' is within ~5% of the true phi for m >= 5 and
over-estimates it by 10-40% below that, hence the `min_mean` floor (default 5).

Grid. As in edgeR, the per-clone profile is computed on a grid of log phi (fits warm-started along the
grid) and interpolated per clone by natural cubic splines; the fits below only need interpolation:
    common   phi:   argmax sum_c l_c(phi)
    binned   phi_k: the same within equal-count bins of log m_c
    trended  phi(m): log phi_c = B(log m_c)' theta, a restricted (natural) cubic spline in log m with
                     df = 0 (constant), 1 (linear) .. 4; constant outside the fitted range of log m.
Weights w_c = 1.

Which clones. Clones identified (finite, determined MLE; see solver) at every grid point, and with
m_c >= min_mean for the phi fits. Excluding non-identified clones does not change the unadjusted profile:
their l_c^P is flat in phi at the boundary (e.g. counts all 1: l_c^P -> 0 for every phi), and their
adjustment is undefined (log det I -> -infinity).

Clone abundance m_c (mean count at the reference depth G, s_t = 1), `mean_def`:
    'positive'  mean of X_ct / s_t over the detected samples
    'all'       mean of X_ct / s_t over all samples, zeros included
    'model'     exp(fitted level) at the clone's phi; for the trend a plug-in fixed point m_c = m_c(phi(m_c))
Frequency f_c = m_c / G, so phi(m) and phi(f) differ by a shift of log G per donor (compare_scales).

Hurdle parameters. With a Hurdle, (a, b) are fitted after phi, by maximizing the hurdle profile
log-likelihood sum_c max_beta l_c(beta; phi_c, a, b) over all identified clones (low-abundance clones are
the ones that inform detection), phi_c from the trend; gradient by the envelope theorem
(CloneLikelihood.grad_detection). With phi_likelihood='conditional' phi does not depend on (a, b), so no
alternation is needed. Known issue (stage 6): with T = 3-5 the plug-in levels make (a, b) somewhat biased
(simulation: a over-estimated by ~0.15 for b = 0.8).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.interpolate import CubicSpline

from tcr_pipeline.model import counts
from tcr_pipeline.model.detection import Hurdle, TruncatedOnly
from tcr_pipeline.model.likelihood import CloneLikelihood
from tcr_pipeline.model.solver import fit, initial_beta

DEFAULT_LOG_PHI_GRID = np.linspace(np.log(0.05), np.log(200.0), 21)


# ----------------------------------------------------------------------------------------------- grid
ADJUSTMENTS = ('none', 'cr', 'orth')


@dataclass
class ProfileGrid:
    log_phi: np.ndarray       # (G,)
    ll: np.ndarray            # (C, G) unadjusted profile l_c^P
    cr: np.ndarray            # (C, G) -1/2 log det I_c (NaN where I_c is not positive definite)
    jac: np.ndarray           # (C, G) log |d lambda / d beta| of the orthogonal level (NaN if p > 1)
    beta: np.ndarray          # (C, G, p) fitted coefficients
    identified: np.ndarray    # (C, G) bool

    @property
    def usable(self):
        """Clones identified at every grid point."""
        return self.identified.all(1)

    def values(self, adjust='orth'):
        if adjust is True:
            adjust = 'cr'
        if adjust is False:
            adjust = 'none'
        if adjust == 'none':
            return self.ll
        if adjust == 'cr':
            return self.ll + self.cr
        if adjust == 'orth':
            return self.ll + self.cr + self.jac
        raise ValueError(f'adjust must be one of {ADJUSTMENTS}')


def orth_jacobian(X, eta, phi):
    """log d lambda / d beta for lambda = log sum_{t: X_t > 0} E[X_t | X_t > 0] (one-column design, d_t = 1)."""
    pos = np.asarray(X) > 0
    r, A, _ = counts._r_and_A(eta, phi)
    tau = np.exp(eta - counts.log_1m_p0(eta, phi))
    num = (tau * (1.0 + r * A) * pos).sum(1)
    den = (tau * pos).sum(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.log(num / den)


def profile_grid(lik, X, D, offset, log_phi_grid=None, beta0=None):
    """Fit every clone at each phi of the grid (largest phi first, warm-started); store l^P, CR, Jacobian, beta."""
    X = np.asarray(X, float)
    D = np.atleast_2d(np.asarray(D, float))
    grid = DEFAULT_LOG_PHI_GRID if log_phi_grid is None else np.sort(np.asarray(log_phi_grid, float))
    C, G, p = X.shape[0], grid.size, D.shape[1]
    offset = np.broadcast_to(np.asarray(offset, float), X.shape)
    ll = np.full((C, G), np.nan)
    cr = np.full((C, G), np.nan)
    jac = np.full((C, G), np.nan)
    beta = np.full((C, G, p), np.nan)
    ident = np.zeros((C, G), bool)
    start = initial_beta(X, D, offset) if beta0 is None else np.array(beta0, float)
    warm = start.copy()
    for g in range(G - 1, -1, -1):
        phi = np.exp(grid[g])
        res = fit(lik, X, D, offset, phi, beta0=warm)
        ll[:, g] = res.loglik
        beta[:, g] = res.beta
        ident[:, g] = res.identified
        sign, logdet = np.linalg.slogdet(-res.hessian)
        cr[:, g] = np.where(res.info_pd & (sign > 0), -0.5 * logdet, np.nan)
        if p == 1 and np.allclose(D, D[0, 0]):
            jac[:, g] = orth_jacobian(X, res.beta @ D.T + offset, phi)
        warm = np.where(res.identified[:, None], res.beta, start)
    return ProfileGrid(log_phi=grid, ll=ll, cr=cr, jac=jac, beta=beta, identified=ident)


class _Curves:
    """Per-clone natural cubic splines y_c(log phi), evaluated at one point per clone (value and slope).
    Outside the grid the value is held at the end point and the slope is 0."""

    def __init__(self, x, Y):
        self.x = np.asarray(x, float)
        self.c = CubicSpline(self.x, np.asarray(Y, float).T, axis=0, bc_type='natural').c   # (4, G-1, C)
        self.n = Y.shape[0]

    def __call__(self, xq):
        x = self.x
        xq = np.broadcast_to(np.asarray(xq, float), (self.n,))
        xc = np.clip(xq, x[0], x[-1])
        i = np.clip(np.searchsorted(x, xc, side='right') - 1, 0, x.size - 2)
        dx = xc - x[i]
        cols = np.arange(self.n)
        c3, c2, c1, c0 = (self.c[k, i, cols] for k in range(4))
        val = ((c3 * dx + c2) * dx + c1) * dx + c0
        der = (3 * c3 * dx + 2 * c2) * dx + c1
        der = np.where(xq == xc, der, 0.0)
        return val, der


def _argmax_1d(x, y):
    """Maximizer of a natural cubic spline through (x, y), and whether it sits at a grid end."""
    cs = CubicSpline(x, y, bc_type='natural')
    fine = np.linspace(x[0], x[-1], 4001)
    j = int(np.argmax(cs(fine)))
    lo, hi = fine[max(j - 1, 0)], fine[min(j + 1, fine.size - 1)]
    if hi > lo:
        r = optimize.minimize_scalar(lambda v: -cs(v), bounds=(lo, hi), method='bounded',
                                     options={'xatol': 1e-6})
        xm = float(r.x)
    else:
        xm = float(fine[j])
    at_edge = (xm <= x[0] + 1e-6) or (xm >= x[-1] - 1e-6)
    return xm, at_edge


# ----------------------------------------------------------------------------------------- abundance
def clone_means(X, log_s, how='positive', level=None):
    """log m_c, the clone's mean count at the reference depth (s_t = 1).

    how: 'positive' (detected samples), 'all' (zeros included), 'model' (pass level = fitted log-level per clone).
    """
    X = np.asarray(X, float)
    if how == 'model':
        if level is None:
            raise ValueError("mean_def='model' needs the fitted levels")
        return np.asarray(level, float)
    y = X / np.exp(np.asarray(log_s, float))[None, :]
    if how == 'positive':
        pos = X > 0
        return np.log((y * pos).sum(1) / np.maximum(pos.sum(1), 1))
    if how == 'all':
        return np.log(y.mean(1))
    raise ValueError(f'unknown mean definition {how!r}')


# --------------------------------------------------------------------------------------------- trend
_RCS_QUANTILES = {2: [0.1, 0.9], 3: [0.1, 0.5, 0.9], 4: [0.05, 0.35, 0.65, 0.95],
                  5: [0.05, 0.275, 0.5, 0.725, 0.95]}


def rcs_basis(x, knots):
    """Restricted cubic spline basis [1, x, s_1(x), ..., s_{K-2}(x)] (linear beyond the outer knots)."""
    x = np.asarray(x, float)
    k = np.asarray(knots, float)
    cols = [np.ones_like(x), x]
    if k.size > 2:
        pos = lambda v: np.maximum(v, 0.0) ** 3
        norm = (k[-1] - k[0]) ** 2
        for j in range(k.size - 2):
            cols.append((pos(x - k[j]) - pos(x - k[-2]) * (k[-1] - k[j]) / (k[-1] - k[-2])
                         + pos(x - k[-1]) * (k[-2] - k[j]) / (k[-1] - k[-2])) / norm)
    return np.column_stack(cols)


@dataclass
class PhiTrend:
    """log phi(m) = B(log m)' theta; log m clamped to the fitted range, log phi to the grid range."""
    knots: np.ndarray
    theta: np.ndarray
    x_range: tuple
    log_phi_range: tuple
    df: int

    def log_phi(self, log_m):
        shape = np.shape(log_m)
        x = np.clip(np.atleast_1d(np.asarray(log_m, float)).ravel(), *self.x_range)
        if self.df == 0:
            v = np.full_like(x, self.theta[0])
        else:
            v = rcs_basis(x, self.knots) @ self.theta
        return np.clip(v, *self.log_phi_range).reshape(shape)

    def __call__(self, log_m):
        return np.exp(self.log_phi(log_m))


def _trend_basis(x, df):
    if df == 0:
        return np.ones((x.size, 1)), np.array([])
    if df == 1:
        knots = np.quantile(x, [0.0, 1.0])
        return rcs_basis(x, knots), knots
    knots = np.quantile(x, _RCS_QUANTILES[df + 1])
    return rcs_basis(x, knots), knots


def fit_trend(curves, log_m, df=3, log_phi_start=0.0, theta0=None):
    """theta maximizing sum_c curves_c(B(log m_c)' theta). Returns (PhiTrend, fraction of clones at a grid end)."""
    x = np.asarray(log_m, float)
    B, knots = _trend_basis(x, df)
    n = x.size
    if theta0 is None or len(theta0) != B.shape[1]:
        theta0 = np.zeros(B.shape[1]); theta0[0] = log_phi_start

    def obj(th):
        v, d = curves(B @ th)
        return -v.sum() / n, -(B.T @ d) / n

    r = optimize.minimize(obj, theta0, jac=True, method='L-BFGS-B',
                          options={'maxiter': 500, 'gtol': 1e-9, 'ftol': 1e-13})
    lp = B @ r.x
    lo, hi = curves.x[0], curves.x[-1]
    edge = float(((lp <= lo + 1e-6) | (lp >= hi - 1e-6)).mean())
    tr = PhiTrend(knots=knots, theta=r.x, x_range=(float(x.min()), float(x.max())),
                  log_phi_range=(float(lo), float(hi)), df=df)
    return tr, edge


def fit_binned(Y, log_phi_grid, log_m, n_bins=10):
    """Separate phi per equal-count bin of log m. Y (n, G) per-clone profile values of the used clones."""
    x = np.asarray(log_m, float)
    edges = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-12
    b = np.clip(np.searchsorted(edges, x, side='right') - 1, 0, n_bins - 1)
    rows = []
    for k in range(n_bins):
        sel = b == k
        if sel.sum() == 0:
            continue
        lp, edge = _argmax_1d(log_phi_grid, Y[sel].sum(0))
        rows.append(dict(bin=k, n=int(sel.sum()), log_m_lo=float(edges[k]), log_m_hi=float(edges[k + 1]),
                         log_m_mid=float(np.median(x[sel])), phi=float(np.exp(lp)), at_edge=edge))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------- detection (a, b)
def fit_detection(X, D, offset, phi, detection, beta0=None, bounds=((-15.0, 15.0), (1e-3, 10.0))):
    """(a, b) of a Hurdle maximizing the profile log-likelihood sum_c max_beta l_c at the given phi (per clone).

    Returns (Hurdle, beta at the optimum, scipy result)."""
    X = np.asarray(X, float)
    n = X.shape[0]
    state = {'beta': beta0}

    def obj(p):
        lik = CloneLikelihood(detection.with_params(*p))
        res = fit(lik, X, D, offset, phi, beta0=state['beta'])
        ok = res.identified
        state['beta'] = np.where(ok[:, None], res.beta, state['beta'] if state['beta'] is not None else res.beta)
        eta = res.beta @ np.atleast_2d(D).T + offset
        g = lik.grad_detection(X, eta).sum(0)
        return -res.loglik.sum() / n, -g / n

    r = optimize.minimize(obj, [detection.a, detection.b], jac=True, method='L-BFGS-B', bounds=bounds,
                          options={'maxiter': 200, 'gtol': 1e-8, 'ftol': 1e-14})
    return detection.with_params(*r.x), state['beta'], r


# -------------------------------------------------------------------------------------------- driver
@dataclass
class DispersionFit:
    detection: object              # the detection model, with fitted (a, b) for a Hurdle
    phi_common: float              # common phi with the chosen adjustment (clones in `used`)
    phi_common_by_adjust: dict     # common phi under 'none', 'cr', 'orth' (same clones)
    trend: object                  # PhiTrend or None
    binned: pd.DataFrame
    log_m: np.ndarray              # (C,) abundance (NaN for non-identified clones)
    identified: np.ndarray         # (C,) bool, identified at every grid phi
    used: np.ndarray               # (C,) bool, identified and m >= min_mean: the clones of the phi fits
    grid: ProfileGrid
    phi_likelihood: str
    adjust: str
    mean_def: str
    min_mean: float
    G: float = None                # reference depth (frequencies f = m / G)
    trend_edge_frac: float = 0.0
    detection_result: object = None

    def phi_clone(self):
        """phi per identified clone from the trend (or the common value); NaN for the others."""
        out = np.full(self.identified.shape, np.nan)
        out[self.identified] = self.phi_at(self.log_m[self.identified])
        return out

    def phi_at(self, log_m):
        return self.trend(log_m) if self.trend is not None else np.full(np.shape(log_m), self.phi_common)

    def phi_at_freq(self, log_f):
        if self.G is None:
            raise ValueError('G (reference depth) not set')
        return self.phi_at(np.asarray(log_f) + np.log(self.G))

    def summary(self):
        out = dict(n_clones=int(self.identified.size), n_identified=int(self.identified.sum()),
                   n_used=int(self.used.sum()), phi_common=self.phi_common,
                   **{f'phi_common_{k}': v for k, v in self.phi_common_by_adjust.items()},
                   phi_likelihood=self.phi_likelihood, adjust=self.adjust, mean_def=self.mean_def,
                   min_mean=self.min_mean, trend_edge_frac=self.trend_edge_frac)
        if isinstance(self.detection, Hurdle):
            out.update(a=self.detection.a, b=self.detection.b, k_min=self.detection.k)
        return out


def fit_dispersion(X, log_s, detection=None, phi_likelihood='conditional', adjust='orth', mean_def='model',
                   df=3, n_bins=10, min_mean=5.0, fit_detection_params=True, log_phi_grid=None,
                   n_mean_iter=10, G=None, grid=None):
    """Common, binned and trended phi for one donor under the null (constant design), then the hurdle (a, b).

    X (C, T) counts of the clones detected >= k_min times; log_s (T,) depth offsets; detection None
    (truncated) or a Hurdle (its a, b are starting values when fit_detection_params). df: trend degrees of
    freedom (0 constant, 1 linear, 2-4 spline) or None for no trend. min_mean: abundance floor of the
    phi fits (counts at the reference depth); the trend is constant below the lowest fitted abundance.
    grid: a ProfileGrid from an earlier call on the same X / phi_likelihood (DispersionFit.grid), to compare
    adjustments, abundance definitions or trends without refitting the clones.
    """
    X = np.asarray(X, float)
    log_s = np.asarray(log_s, float)
    T = X.shape[1]
    D = np.ones((T, 1))
    det = TruncatedOnly() if detection is None else detection
    if phi_likelihood == 'conditional':
        lik_phi = CloneLikelihood(TruncatedOnly())
    elif phi_likelihood == 'full':
        lik_phi = CloneLikelihood(det)
    else:
        raise ValueError("phi_likelihood must be 'conditional' or 'full'")

    if grid is None:
        grid = profile_grid(lik_phi, X, D, log_s, log_phi_grid)
    elif grid.ll.shape[0] != X.shape[0]:
        raise ValueError('grid was computed on a different set of clones')
    xg = grid.log_phi
    ident = grid.usable
    Y_all = grid.values(adjust)
    level = _Curves(xg, grid.beta[ident, :, 0])

    # abundance of every identified clone, at the common phi of all identified clones (first pass)
    lp_first, _ = _argmax_1d(xg, Y_all[ident].sum(0))
    x_id = (level(np.full(ident.sum(), lp_first))[0] if mean_def == 'model'
            else clone_means(X[ident], log_s, mean_def))
    floor = -np.inf if not min_mean else np.log(min_mean)
    sub = x_id >= floor                                   # within the identified clones
    used = np.zeros_like(ident)
    used[np.flatnonzero(ident)[sub]] = True
    if sub.sum() < 10:
        raise ValueError(f'only {int(sub.sum())} identified clones with m >= {min_mean}')

    common = {k: float(np.exp(_argmax_1d(xg, grid.values(k)[used].sum(0))[0])) for k in ADJUSTMENTS}
    lp0 = np.log(common[adjust if isinstance(adjust, str) else ('cr' if adjust else 'none')])
    Y = Y_all[used]
    curves = _Curves(xg, Y)
    if mean_def == 'model':
        x_id = level(np.full(ident.sum(), lp0))[0]
    x = x_id[sub]

    trend, edge = None, 0.0
    if df is not None:
        theta = None
        for _ in range(n_mean_iter if mean_def == 'model' else 1):
            trend, edge = fit_trend(curves, x, df=df, log_phi_start=lp0, theta0=theta)
            theta = trend.theta
            if mean_def != 'model':
                break
            x_new = level(trend.log_phi(x_id))[0]                # all identified clones, phi from the trend
            moved = np.max(np.abs(x_new[sub] - x))
            x_id = x_new
            x = x_id[sub]
            if moved < 1e-4:
                break
        trend, edge = fit_trend(curves, x, df=df, log_phi_start=lp0, theta0=theta)
    binned = fit_binned(Y, xg, x, n_bins) if n_bins else pd.DataFrame()

    det_res = None
    if isinstance(det, Hurdle) and fit_detection_params:
        lphi_c = trend.log_phi(x_id) if trend is not None else np.full(x_id.size, lp0)
        gi = np.abs(xg[None, :] - lphi_c[:, None]).argmin(1)
        b0 = grid.beta[ident][np.arange(ident.sum()), gi]
        det, _, det_res = fit_detection(X[ident], D, log_s, np.exp(lphi_c), det, beta0=b0)

    log_m = np.full(X.shape[0], np.nan)
    log_m[ident] = x_id
    return DispersionFit(detection=det, phi_common=float(np.exp(lp0)), phi_common_by_adjust=common,
                         trend=trend, binned=binned, log_m=log_m, identified=ident, used=used, grid=grid,
                         phi_likelihood=phi_likelihood, adjust=adjust, mean_def=mean_def, min_mean=min_mean,
                         G=G, trend_edge_frac=edge, detection_result=det_res)


# ------------------------------------------------------------------------------------ across donors
def compare_scales(fits, n=60):
    """Between-donor spread of the phi curves against log m and against log f = log m - log G.

    fits: dict name -> DispersionFit (with G set). Over the abundance range all donors share, returns the
    curves (long table) and the mean between-donor SD of log phi on each scale; the scale on which donors
    agree better is the one in which the noise is shared.
    """
    rows, spread = [], {}
    for scale in ('m', 'f'):
        shift = {k: (0.0 if scale == 'm' else np.log(f.G)) for k, f in fits.items()}
        lo = max(f.trend.x_range[0] - shift[k] for k, f in fits.items())
        hi = min(f.trend.x_range[1] - shift[k] for k, f in fits.items())
        if hi <= lo:
            spread[scale] = np.nan
            continue
        u = np.linspace(lo, hi, n)
        curves = np.array([f.trend.log_phi(u + shift[k]) for k, f in fits.items()])
        spread[scale] = float(curves.std(0, ddof=1).mean()) if len(fits) > 1 else 0.0
        for k, cv in zip(fits, curves):
            rows += [dict(scale=scale, donor=k, x=xx, log_phi=yy) for xx, yy in zip(u, cv)]
    return pd.DataFrame(rows), spread
