"""
Stage 5 of the NB model rebuild: dispersion (block D).
  - derivative pieces: hurdle d/d(a, b), the orthogonal-level Jacobian, orthogonality of E[X | X > 0]
  - grid + spline interpolation reproduces the exact profile optimum
  - recovery of a known common phi, of a flat phi (no spurious trend) and of a phi(m) trend, in simulation
  - plain Cox-Reid fails at low abundance; the orthogonalized adjustment does not
  - hurdle (a, b) recovered; non-identified clones have a flat profile; spline basis; compare_scales
Run:  pytest -q tests/test_model_stage_5.py      (about a minute)
"""

import numpy as np
import pytest
from scipy import optimize

from tcr_pipeline.model import counts, CloneLikelihood, Hurdle, TruncatedOnly, fit, simulate
from tcr_pipeline.model import dispersion as dsp


def _log_s(rng, T, sd=0.3):
    v = rng.normal(0, sd, T)
    return v - v.mean()


# ----------------------------------------------------------------------------------------- pieces
@pytest.mark.parametrize('k_min', [0, 1, 2, 3])
def test_hurdle_parameter_gradient_matches_fd(k_min):
    rng = np.random.default_rng(1 + k_min)
    C, T = 30, 5
    eta = rng.uniform(-3, 5, (C, T))
    R = rng.random((C, T)) < 0.6
    R[:, :k_min] = True                                   # every row satisfies the selection
    X = np.where(R, 3.0, 0.0)
    det = Hurdle(0.3, 0.7, 1.0, k_min)
    lik = CloneLikelihood(det)
    g = lik.grad_detection(X, eta)
    h = 1e-6
    for j, (da, db) in enumerate([(h, 0), (0, h)]):
        lp = CloneLikelihood(det.with_params(det.a + da, det.b + db)).loglik(X, eta, 2.0)
        lm = CloneLikelihood(det.with_params(det.a - da, det.b - db)).loglik(X, eta, 2.0)
        np.testing.assert_allclose(g[:, j], (lp - lm) / (2 * h), rtol=1e-5, atol=1e-6)


def test_orth_jacobian_matches_fd():
    rng = np.random.default_rng(3)
    C, T = 50, 4
    X = np.where(rng.random((C, T)) < 0.7, 2.0, 0.0)
    X[:, 0] = 1.0
    log_s = _log_s(rng, T)
    beta = rng.uniform(-3, 5, C)
    for phi in (0.3, 2.0, 20.0):
        def lam(b):
            eta = b[:, None] + log_s[None, :]
            tau = np.exp(eta - counts.log_1m_p0(eta, phi))
            return np.log((tau * (X > 0)).sum(1))
        h = 1e-6
        fd = (lam(beta + h) - lam(beta - h)) / (2 * h)
        an = np.exp(dsp.orth_jacobian(X, beta[:, None] + log_s[None, :], phi))
        np.testing.assert_allclose(an, fd, rtol=1e-6)


@pytest.mark.parametrize('mu,phi', [(0.3, 1.0), (2.0, 2.0), (5.0, 0.5), (40.0, 3.0)])
def test_truncated_mean_is_orthogonal_to_phi(mu, phi):
    """E[ d l/d phi |_tau * d l/d tau ] = 0 for the truncated NB in the (tau = E[X | X > 0], phi) parametrization."""
    x = np.arange(1, 20000, dtype=float)

    def eta_of(tau, ph):                                   # invert tau = mu / (1 - P0)
        return optimize.brentq(lambda e: np.exp(e - counts.log_1m_p0(e, ph)) - tau, -30, 30, xtol=1e-14)

    eta0 = np.log(mu)
    tau0 = np.exp(eta0 - counts.log_1m_p0(eta0, phi))
    p = np.exp(counts.truncnb_logpmf(x, eta0, phi))
    h = 1e-5
    l = lambda tau, ph: counts.truncnb_logpmf(x, eta_of(tau, ph), ph)
    s_tau = (l(tau0 * (1 + h), phi) - l(tau0 * (1 - h), phi)) / (2 * h * tau0)
    s_phi = (l(tau0, phi * (1 + h)) - l(tau0, phi * (1 - h))) / (2 * h * phi)
    cross = (p * s_tau * s_phi).sum()
    scale = np.sqrt((p * s_tau ** 2).sum() * (p * s_phi ** 2).sum())
    assert abs(cross) / scale < 1e-4
    # the log-mu parametrization is NOT orthogonal under truncation (this is why plain Cox-Reid fails)
    s_eta = counts.truncnb_deta(x, eta0, phi)[0]
    s_phi_eta = (counts.truncnb_logpmf(x, eta0, phi * (1 + h)) - counts.truncnb_logpmf(x, eta0, phi * (1 - h))) / (2 * h * phi)
    corr = (p * s_eta * s_phi_eta).sum() / np.sqrt((p * s_eta ** 2).sum() * (p * s_phi_eta ** 2).sum())
    if mu < 3:
        assert abs(corr) > 0.05


def test_rcs_basis_is_linear_beyond_outer_knots():
    knots = np.array([0.0, 1.0, 2.5, 4.0])
    x = np.array([-3.0, -2.0, -1.0, 5.0, 6.0, 7.0])
    B = dsp.rcs_basis(x, knots)
    np.testing.assert_allclose(B[2] - 2 * B[1] + B[0], 0, atol=1e-12)
    np.testing.assert_allclose(B[5] - 2 * B[4] + B[3], 0, atol=1e-12)


def test_non_identified_clones_have_flat_profile():
    X = np.ones((5, 4))                                    # truncated clones with all counts 1
    g = dsp.profile_grid(CloneLikelihood(TruncatedOnly()), X, np.ones((4, 1)), np.zeros(4))
    assert not g.usable.any()
    assert np.ptp(g.ll) < 1e-4                             # sup l^P = 0 for every phi


# ----------------------------------------------------------------------------------------- simulations
@pytest.fixture(scope='module')
def flat_truncated():
    rng = np.random.default_rng(11)
    T = 4
    log_s = _log_s(rng, T)
    sim = simulate.simulate_clones(rng, 50000, log_s, rng.uniform(np.log(0.05), np.log(300), 50000), 2.0, None)
    return sim, log_s


@pytest.fixture(scope='module')
def trended_hurdle():
    rng = np.random.default_rng(12)
    T = 4
    log_s = _log_s(rng, T)
    true_phi = lambda lm: np.exp(0.2 + 0.25 * np.clip(lm, 0, 5))
    det = Hurdle(0.5, 0.8, np.log(5), 2)
    sim = simulate.simulate_clones(rng, 60000, log_s, rng.uniform(np.log(0.05), np.log(300), 60000), true_phi, det)
    return sim, log_s, true_phi, det


def test_grid_optimum_matches_exact_profile(flat_truncated):
    sim, log_s = flat_truncated
    X = sim['X'][:4000]
    D = np.ones((X.shape[1], 1))
    lik = CloneLikelihood(TruncatedOnly())
    g = dsp.profile_grid(lik, X, D, log_s)
    u = g.usable
    lp_grid, _ = dsp._argmax_1d(g.log_phi, g.values('cr')[u].sum(0))

    def exact(lp):
        r = fit(lik, X[u], D, log_s, np.exp(lp))
        return -(r.loglik - 0.5 * np.log(-r.hessian[:, 0, 0])).sum()
    lp_exact = optimize.minimize_scalar(exact, bounds=(lp_grid - 0.5, lp_grid + 0.5), method='bounded',
                                        options={'xatol': 1e-5}).x
    assert abs(lp_grid - lp_exact) < 0.01


def test_common_phi_recovered_and_unadjusted_is_biased(flat_truncated):
    sim, log_s = flat_truncated
    f = dsp.fit_dispersion(sim['X'], log_s, df=None, n_bins=0)
    c = f.phi_common_by_adjust
    assert abs(np.log(c['orth'] / 2.0)) < 0.05, c
    assert c['none'] > 2.0 * 1.2, c                       # plain profile over-estimates phi (Neyman-Scott)


def test_plain_cox_reid_fails_at_low_abundance_orth_does_not(flat_truncated):
    sim, log_s = flat_truncated
    X = sim['X']
    g = dsp.profile_grid(CloneLikelihood(TruncatedOnly()), X, np.ones((X.shape[1], 1)), log_s)
    u = g.usable
    x = sim['log_m'][u]                                    # true abundance, so binning is not the issue
    low = (x > np.log(1.5)) & (x < np.log(5))
    lp_cr, _ = dsp._argmax_1d(g.log_phi, g.values('cr')[u][low].sum(0))
    lp_or, _ = dsp._argmax_1d(g.log_phi, g.values('orth')[u][low].sum(0))
    assert np.exp(lp_cr) < 0.6 * 2.0
    assert abs(lp_or - np.log(2.0)) < 0.25


def test_flat_phi_gives_flat_trend(flat_truncated):
    sim, log_s = flat_truncated
    f = dsp.fit_dispersion(sim['X'], log_s, df=2, n_bins=6)
    q = np.quantile(f.log_m[f.used], [0.05, 0.5, 0.95])
    lp = np.log(f.trend(q))
    assert np.all(np.abs(lp - np.log(2.0)) < 0.1), np.exp(lp)
    assert np.all(np.abs(np.log(f.binned.phi / 2.0)) < 0.12), f.binned


@pytest.mark.parametrize('mean_def', ['model', 'positive', 'all'])
def test_trend_and_bins_recover_phi_of_m(trended_hurdle, mean_def):
    sim, log_s, true_phi, det = trended_hurdle
    f = dsp.fit_dispersion(sim['X'], log_s, Hurdle(0.0, 0.5, det.c, 2), df=2, n_bins=8, mean_def=mean_def,
                           fit_detection_params=(mean_def == 'model'))
    q = np.quantile(f.log_m[f.used], [0.05, 0.25, 0.5, 0.75, 0.95])
    err = np.log(f.trend(q) / true_phi(q))
    assert np.all(np.abs(err) < 0.1), (np.round(f.trend(q), 2), np.round(true_phi(q), 2))
    errb = np.log(f.binned.phi.values / true_phi(f.binned.log_m_mid.values))
    assert np.all(np.abs(errb) < 0.15), f.binned
    if mean_def == 'model':
        # (a, b) by profile ML: close, with a known small-sample upward bias in a (stage 6)
        assert abs(f.detection.a - det.a) < 0.2 and abs(f.detection.b - det.b) < 0.1, f.summary()


def test_compare_scales_prefers_the_shared_scale():
    """Two donors share phi(f) but differ in depth G: the curves agree on the f scale, not on the m scale."""
    fits = {}
    for name, G in (('d1', 2e5), ('d2', 2e6)):
        # log phi = 0.5 + 0.3 (log m - log G + log 1e5): a function of log f = log m - log G only
        tr = dsp.PhiTrend(knots=np.array([0.0, 1.0]), theta=np.array([0.5 + 0.3 * (np.log(1e5) - np.log(G)), 0.3]),
                          x_range=(-5.0 + np.log(G / 1e5), 5.0 + np.log(G / 1e5)), log_phi_range=(-5.0, 5.0), df=1)
        fits[name] = dsp.DispersionFit(detection=TruncatedOnly(), phi_common=1.0, phi_common_by_adjust={},
                                       trend=tr, binned=None, log_m=None, identified=None, used=None, grid=None,
                                       phi_likelihood='conditional', adjust='orth', mean_def='model',
                                       min_mean=5.0, G=G)
    _, spread = dsp.compare_scales(fits)
    assert spread['f'] < 1e-8 < spread['m']
