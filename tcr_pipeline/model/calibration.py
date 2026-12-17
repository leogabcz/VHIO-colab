"""
calibration.py — checks of the fitted model against data simulated from itself (block F).

Stage 6: does the dispersion fit recover the truth on a donor's own design?
    dispersion_recovery(dfit, log_s)  simulates from a fitted donor model, refits, and compares:
        truth  levels  = the donor's fitted abundances log m_c (identified clones; optionally subsampled)
               phi     = the donor's fitted trend phi(m)  ('trend')  or its common phi for all clones ('flat')
               (a, b)  = the donor's fitted hurdle parameters (when the model is a hurdle)
               depths  = the donor's own log s_t
        data   one count vector per clone, conditional on K >= k_min (the distribution the likelihood
               conditions on), so the clone set and abundance mix match the donor's
    bias_correct_trend(dfit, log_s)   one-step parametric-bootstrap correction of the phi trend, from the same
               simulations: log phi_bc = log phi_hat - (mean log phi* - log phi_hat).
    In a donor-like design (T = 5, b = 0.2) the uncorrected trend is ~10 % too high at m = 5, ~5 % at m = 20
    and unbiased from m ~ 100; common phi (orth) +2 %, plain CR -5 %, no adjustment +47 %; (a, b) errors
    +0.03 / -0.01.
    Non-identified clones (mostly counts all 1) are not in the truth: they have no fitted level, and they
    carry no information on phi.

LODO (stage 7): lodo(data, fits, how, scale, hurdle) runs the trend / step tests on each held-out donor with phi
pooled from the other donors; lodo_summary gives FPR, GC lambda and BH false discoveries per donor.
"""

import numpy as np
import pandas as pd

from tcr_pipeline.model.lrt import bh, gc_lambda

from tcr_pipeline.model.detection import Hurdle
from tcr_pipeline.model.dispersion import fit_dispersion, ADJUSTMENTS, PhiTrend, rcs_basis
from tcr_pipeline.model.simulate import simulate_conditional


def _simulate_refit(dfit, log_s, n_rep, truth, max_clones, seed, fit_kwargs):
    """Yield (phi_true function, true detection, refitted DispersionFit, n clones) for each replicate."""
    rng = np.random.default_rng(seed)
    lm = dfit.log_m[dfit.identified]
    if max_clones and lm.size > max_clones:
        lm = rng.choice(lm, max_clones, replace=False)
    det = dfit.detection if isinstance(dfit.detection, Hurdle) else None
    k_min = det.k if det is not None else 2
    if truth == 'flat':
        phi_true = lambda v: np.full(np.shape(v), dfit.phi_common)
    else:
        phi_true = dfit.phi_at
    settings = dict(df=(None if truth == 'flat' else dfit.trend.df if dfit.trend is not None else None),
                    min_mean=dfit.min_mean, mean_def=dfit.mean_def, adjust=dfit.adjust,
                    phi_likelihood=dfit.phi_likelihood, n_bins=0, G=dfit.G)
    settings.update(fit_kwargs)
    for rep in range(n_rep):
        sim = simulate_conditional(rng, log_s, lm, phi_true, det, k_min)
        X = sim['X'][sim['keep']]
        start = det.with_params(0.0, 0.5) if det is not None else None     # deliberately wrong start
        f = fit_dispersion(X, log_s, start, fit_detection_params=det is not None, **settings)
        yield phi_true, det, f, X.shape[0]


def dispersion_recovery(dfit, log_s, n_rep=3, truth='trend', max_clones=30000, at_m=(5, 20, 100, 1000),
                        seed=0, **fit_kwargs):
    """Simulate n_rep data sets from a fitted donor model, refit each, and tabulate estimate vs truth.

    truth: 'trend' (phi = dfit's trend) or 'flat' (phi = dfit.phi_common for every clone).
    fit_kwargs override the settings copied from dfit (df, min_mean, mean_def, adjust, phi_likelihood).
    Returns a DataFrame, one row per replicate, with
        flat:  phi_true and the common phi under each adjustment ('none', 'cr', 'orth')
        trend: true and fitted phi at the abundances at_m
        a, b:  fitted and true hurdle parameters (hurdle models)
    """
    rows = []
    for rep, (phi_true, det, f, n) in enumerate(_simulate_refit(dfit, log_s, n_rep, truth, max_clones, seed,
                                                                 fit_kwargs)):
        row = dict(rep=rep, clones=n, used=int(f.used.sum()))
        if truth == 'flat':
            row['phi_true'] = float(dfit.phi_common)
            row.update({f'phi_{k}': v for k, v in f.phi_common_by_adjust.items()})
        elif f.trend is not None:
            for m in at_m:
                row[f'true_m{m}'] = float(phi_true(np.log(m)))
                row[f'fit_m{m}'] = float(f.phi_at(np.log(m)))
        if det is not None:
            row.update(a_true=det.a, a_fit=f.detection.a, b_true=det.b, b_fit=f.detection.b)
        rows.append(row)
    return pd.DataFrame(rows)


def bias_correct_trend(dfit, log_s, n_rep=3, max_clones=30000, seed=0, n_grid=60):
    """Parametric-bootstrap bias correction of the phi trend (one step).

    Data are simulated from the fitted model itself and refitted; with u = log m,
        bias(u) = mean_r log phi*_r(u) - log phi_hat(u),     log phi_bc(u) = log phi_hat(u) - bias(u),
    and the corrected curve is re-expressed in the same spline basis (least squares on a grid of u).
    Returns (corrected PhiTrend, DataFrame of u, log phi_hat, bias).
    """
    tr = dfit.trend
    if tr is None:
        raise ValueError('dfit has no trend')
    u = np.linspace(*tr.x_range, n_grid)
    base = tr.log_phi(u)
    refits = np.array([f.trend.log_phi(u) for _, _, f, _ in
                       _simulate_refit(dfit, log_s, n_rep, 'trend', max_clones, seed, {})])
    bias = refits.mean(0) - base
    target = base - bias
    B = rcs_basis(u, tr.knots) if tr.df > 0 else np.ones((u.size, 1))
    theta = np.linalg.lstsq(B, target, rcond=None)[0]
    corrected = PhiTrend(knots=tr.knots, theta=theta, x_range=tr.x_range, log_phi_range=tr.log_phi_range, df=tr.df)
    return corrected, pd.DataFrame(dict(log_m=u, log_phi_hat=base, bias=bias, log_phi_bc=corrected.log_phi(u)))


def summarize_recovery(tab):
    """Mean log-ratio estimate / truth (x100 ~ % bias) and mean (a, b) errors over replicates."""
    out = {}
    if 'phi_true' in tab:
        for k in ADJUSTMENTS:
            out[f'common {k} (% bias)'] = 100 * np.log(tab[f'phi_{k}'] / tab['phi_true']).mean()
    for c in [c for c in tab.columns if c.startswith('fit_m')]:
        m = c[5:]
        out[f'trend at m={m} (% bias)'] = 100 * np.log(tab[c] / tab[f'true_m{m}']).mean()
    if 'a_fit' in tab:
        out['a error'] = (tab['a_fit'] - tab['a_true']).mean()
        out['b error'] = (tab['b_fit'] - tab['b_true']).mean()
    return pd.Series(out)


# ------------------------------------------------------------------------------------------------ LODO
def lodo(data, fits, how='min', scale='f', hurdle=True, hurdle_start=(0.44, 0.18), f_ref=1e-5, step=True,
         step_min_side=2, step_min_k=3, verbose=True):
    """Leave-one-donor-out: phi from the other donors (PooledPhi), tests on the held-out donor (no true changes).

    data: name -> dict(X, log_s, days, G) (utils.count_matrix); fits: name -> DispersionFit (stage 5).
    hurdle: test with a Hurdle (its (a, b) refitted on the held-out donor, start hurdle_start at
    log mu_ref = log(f_ref * G)) or with the truncated likelihood.
    Returns one DataFrame with all clones of all held-out donors (column 'donor').
    """
    import time
    from tcr_pipeline.model.lrt import PooledPhi, test_subject
    out = []
    for held, d in data.items():
        t0 = time.time()
        pool = PooledPhi({k: f for k, f in fits.items() if k != held}, how=how, scale=scale)
        det = Hurdle(hurdle_start[0], hurdle_start[1], np.log(f_ref * d['G']), 2) if hurdle else None
        res, det_fit = test_subject(d['X'], d['log_s'], d['days'], pool, G=d['G'], detection=det, step=step,
                                    step_min_side=step_min_side, step_min_k=step_min_k)
        res.insert(0, 'donor', str(held))
        if isinstance(det_fit, Hurdle):
            res['a'], res['b'] = det_fit.a, det_fit.b
        out.append(res)
        if verbose:
            print(f'  {held}: {len(res)} clones, {time.time() - t0:.0f} s', flush=True)
    return pd.concat(out, ignore_index=True)


def lodo_summary(df, k_min=3, f_min=None, q=0.1, tests=('trend', 'step', 'comb')):
    """Per held-out donor: clones tested, FPR at p < 0.05, GC lambda and BH discoveries (all false) per test.

    Filter: K >= k_min and (if given) f >= f_min; within that, each test uses the clones that have its p-value
    (H0 and H1 identified). BH within the filtered clones of each donor.
    """
    rows = []
    for donor, g in df.groupby('donor', sort=False):
        keep = g['identified0'] & (g['K'] >= k_min)
        if f_min is not None:
            keep &= g['f'] >= f_min
        k = g[keep]
        row = {'donor': donor, 'tested': int(len(k))}
        for t in tests:
            col = f'p_{t}'
            if col not in k or k[col].notna().sum() == 0:
                continue
            p = k[col].dropna()
            row[f'n {t}'] = int(len(p))
            row[f'FPR {t} (%)'] = 100 * float((p < 0.05).mean())
            row[f'lambda {t}'] = gc_lambda(p)
            row[f'false disc. {t}'] = int((bh(p) < q).sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index('donor')
