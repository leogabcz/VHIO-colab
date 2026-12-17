"""
lrt.py — likelihood-ratio tests per clone (block E), and the phi a test subject gets from the donors.

For a subject (patient, or a held-out donor in LODO) with counts X (C, T), depth offsets log s_t and days:

phi per clone. m_c = mean of X_ct / s_t over the detected samples ('positive', which matched the model-based
level in stage 5); phi_c = phi(log m_c) from the donors (PooledPhi), on the frequency scale (f = m / G, the
donor curves are moved by each subject's G) or the count scale (m used as is).

Detection. TruncatedOnly, or a Hurdle whose (a, b) are fitted on the SUBJECT's own clones under H0 with the
phi_c above (detection depends on the sample's depth and quality, so it is a nuisance of the subject).

Tests, with the same clone likelihood under H0 and H1 (counts + detection + selection):
    trend   H0: log mu_ct = b0 + log s_t;   H1: + b1 tau_t;      LR ~ chi2_1
    step    H1: + delta 1(t >= k) for each split k with >= min_side samples on both sides;
            LR_step = max_k LR_k, p_step = min(1, n_splits * P(chi2_1 > LR_step))   (Bonferroni over splits)
            only for clones with K >= step_min_k
    combined  Cauchy combination of p_trend and p_step (Liu & Xie 2020; valid under dependence)
LR = 2 (sup l1 - sup l0) >= 0. A clone is testable only when BOTH its H0 and its H1 fit are identified
(finite, determined MLE). The chi2 reference needs an interior maximum: in simulation from the model itself,
hurdle clones with K = 2 whose H1 slope runs to the bound had FPR 53 % at p < 0.05, against ~4 % for the
identified ones. For the step test a split counts only where its fit is identified; p_step is NaN when no
split is.
"""

import numpy as np
import pandas as pd
from scipy import stats

from tcr_pipeline.model.detection import Hurdle, TruncatedOnly
from tcr_pipeline.model.dispersion import clone_means, fit_detection, fit_trend, _Curves
from tcr_pipeline.model.likelihood import CloneLikelihood
from tcr_pipeline.model.solver import fit, time_design


# ------------------------------------------------------------------------------------------- helpers
def bh(p):
    """Benjamini-Hochberg q-values (NaN kept as NaN)."""
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    n = ok.sum()
    if n == 0:
        return q
    o = np.argsort(p[ok])
    r = p[ok][o] * n / np.arange(1, n + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    qq = np.empty(n)
    qq[o] = np.minimum(r, 1.0)
    q[ok] = qq
    return q


def cauchy_combine(*ps):
    """Cauchy combination of p-values with equal weights; NaN entries are left out per row."""
    P = np.column_stack([np.asarray(p, float) for p in ps])
    P = np.clip(P, 1e-300, 1 - 1e-16)
    t = np.tan((0.5 - P) * np.pi)
    w = np.isfinite(P)
    tm = np.where(w, t, 0.0).sum(1) / np.maximum(w.sum(1), 1)
    out = 0.5 - np.arctan(tm) / np.pi
    out[w.sum(1) == 0] = np.nan
    return out


def gc_lambda(p):
    """Genomic-control lambda: median chi2_1 quantile of the p-values / its null median (0.455)."""
    p = np.asarray(p, float)
    p = p[np.isfinite(p)]
    if p.size == 0:
        return np.nan
    return float(np.median(stats.chi2.isf(np.clip(p, 1e-300, 1), 1)) / stats.chi2.ppf(0.5, 1))


# ------------------------------------------------------------------------------------- donor phi pool
class PooledPhi:
    """phi(log m) for a subject of depth G, from several donors' DispersionFits.

    scale 'f': donor curves are compared at the same frequency f = m / G (subject) = m_d / G_d (donor);
    scale 'm': at the same count m.
    how 'min'   pointwise minimum over donors (the noisiest donor at each abundance; conservative)
        'mean'  mean of log phi over donors
        'joint' one trend fitted to all donors' clones together (their profile curves summed), on the chosen scale
    Outside a donor's fitted abundance range its curve is held constant (as in PhiTrend).
    """

    def __init__(self, fits, how='min', scale='f', df=None):
        self.fits = dict(fits)
        self.how, self.scale = how, scale
        if how not in ('min', 'mean', 'joint'):
            raise ValueError("how must be 'min', 'mean' or 'joint'")
        if scale not in ('f', 'm'):
            raise ValueError("scale must be 'f' or 'm'")
        if scale == 'f' and any(f.G is None for f in self.fits.values()):
            raise ValueError("scale 'f' needs G on every DispersionFit")
        self.joint = None
        if how == 'joint':
            Ys, xs = [], []
            for f in self.fits.values():
                Ys.append(f.grid.values(f.adjust)[f.used])
                xs.append(f.log_m[f.used] - (np.log(f.G) if scale == 'f' else 0.0))
            grid = next(iter(self.fits.values())).grid.log_phi
            if any(not np.allclose(f.grid.log_phi, grid) for f in self.fits.values()):
                raise ValueError('joint pooling needs the same log-phi grid for every donor')
            d = df if df is not None else next(iter(self.fits.values())).trend.df
            self.joint, _ = fit_trend(_Curves(grid, np.vstack(Ys)), np.concatenate(xs), df=d)

    def log_phi(self, log_m, G=None):
        log_m = np.asarray(log_m, float)
        if self.scale == 'f':
            if G is None:
                raise ValueError("scale 'f' needs the subject's G")
            u = log_m - np.log(G)                                       # log frequency
            if self.joint is not None:
                return self.joint.log_phi(u)
            curves = np.array([f.trend.log_phi(u + np.log(f.G)) for f in self.fits.values()])
        else:
            if self.joint is not None:
                return self.joint.log_phi(log_m)
            curves = np.array([f.trend.log_phi(log_m) for f in self.fits.values()])
        return curves.min(0) if self.how == 'min' else curves.mean(0)

    def __call__(self, log_m, G=None):
        return np.exp(self.log_phi(log_m, G))


# ------------------------------------------------------------------------------------------- tests
def test_subject(X, log_s, days, phi, G=None, detection=None, fit_detection_params=True, step=True,
                 step_min_side=2, step_min_k=3):
    """Trend and step LR tests for every clone of one subject.

    phi: PooledPhi, or any callable phi(log_m, G) / phi(log_m), or a number.
    detection: None (truncated) or a Hurdle (start values; its (a, b) are refitted on this subject under H0).
    Returns (DataFrame, detection model used). Columns: K, log_m, f, phi, identified0, identified1, level, slope,
    se_slope, lr_trend, p_trend, [step_k, step_day, step_delta, lr_step, p_step, n_splits], p_comb.
    """
    X = np.asarray(X, float)
    log_s = np.asarray(log_s, float)
    days = np.asarray(days, float)
    C, T = X.shape
    K = (X > 0).sum(1)
    log_m = clone_means(X, log_s, 'positive')
    if callable(phi):
        try:
            phi_c = np.asarray(phi(log_m, G), float)
        except TypeError:
            phi_c = np.asarray(phi(log_m), float)
    else:
        phi_c = np.full(C, float(phi))
    det = TruncatedOnly() if detection is None else detection
    D0 = np.ones((T, 1))
    if isinstance(det, Hurdle) and fit_detection_params:
        det, _, _ = fit_detection(X, D0, log_s, phi_c, det)
    lik = CloneLikelihood(det)

    r0 = fit(lik, X, D0, log_s, phi_c)
    D1 = time_design(days, 'trend')
    b1 = np.column_stack([r0.beta[:, 0], np.zeros(C)])
    r1 = fit(lik, X, D1, log_s, phi_c, beta0=b1)
    lr = np.maximum(2 * (r1.loglik - r0.loglik), 0.0)
    ok0 = r0.identified
    out = pd.DataFrame({'K': K, 'log_m': log_m, 'f': np.exp(log_m) / G if G else np.nan, 'phi': phi_c,
                        'identified0': ok0, 'identified1': r1.identified, 'level': r0.beta[:, 0],
                        'slope': r1.beta[:, 1], 'se_slope': r1.se[:, 1],
                        'lr_trend': np.where(ok0 & r1.identified, lr, np.nan),
                        'p_trend': np.where(ok0 & r1.identified, stats.chi2.sf(lr, 1), np.nan)})

    p_step = np.full(C, np.nan)
    splits = list(range(step_min_side, T - step_min_side + 1)) if step else []
    if splits:
        sel = ok0 & (K >= step_min_k)
        idx = np.flatnonzero(sel)
        best = np.zeros(idx.size); best_k = np.full(idx.size, -1); best_d = np.full(idx.size, np.nan)
        any_ok = np.zeros(idx.size, bool)
        for k in splits:
            Dk = time_design(days, ('step', k))
            rk = fit(lik, X[idx], Dk, log_s, phi_c[idx], beta0=np.column_stack([r0.beta[idx, 0], np.zeros(idx.size)]))
            lk = np.where(rk.identified, np.maximum(2 * (rk.loglik - r0.loglik[idx]), 0.0), 0.0)
            any_ok |= rk.identified
            better = rk.identified & ((lk > best) | (best_k < 0))
            best = np.where(better, lk, best)
            best_k = np.where(better, k, best_k)
            best_d = np.where(better, rk.beta[:, 1], best_d)
        ps = np.where(any_ok, np.minimum(1.0, len(splits) * stats.chi2.sf(best, 1)), np.nan)
        p_step[idx] = ps
        for name, vals, fill in (('step_k', best_k, -1), ('step_delta', best_d, np.nan), ('lr_step', best, np.nan)):
            col = np.full(C, fill, dtype=float)
            col[idx] = vals
            out[name] = col
        out['step_day'] = np.where(out['step_k'] >= 0, days[np.clip(out['step_k'].fillna(-1).astype(int), 0, T - 1)], np.nan)
        out['p_step'] = p_step
        out['n_splits'] = len(splits)
    out['p_comb'] = cauchy_combine(out['p_trend'], p_step) if splits else out['p_trend']
    return out, det
