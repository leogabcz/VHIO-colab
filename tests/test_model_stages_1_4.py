"""
Stages 1-4 of the NB model rebuild.
  1  NB / truncated-NB probabilities match SciPy
  2  the generic solver recovers known parameters (and its covariance is calibrated)
  3  the hurdle likelihood, including P(K >= k_min), matches direct enumeration
  4  analytic eta- and beta-derivatives match finite differences; vectorized = scalar reference
Run:  pytest -q tests/test_model_stages_1_4.py
"""

import itertools
import math

import numpy as np
import pytest
from scipy import optimize, stats

from tcr_pipeline.model import counts, CloneLikelihood, Hurdle, TruncatedOnly, fit, time_design
from tcr_pipeline.model.likelihood import hessian_dense

ETAS = np.log(np.array([1e-3, 0.05, 0.7, 3.0, 40.0, 900.0, 1e5]))
PHIS = np.array([1e-2, 0.3, 1.5, 8.0, 1e4])


# ----------------------------------------------------------------------------------------- helpers
def scipy_nb(x, mu, phi):
    return stats.nbinom(phi, phi / (phi + mu)).logpmf(x)


def sample_truncnb(rng, mu, phi):
    """Exact draws from NB(mu, phi) | X > 0 by inverse transform."""
    d = stats.nbinom(phi, phi / (phi + mu))
    p0 = d.pmf(0)
    u = p0 + (1 - p0) * rng.random(np.shape(mu))
    return np.maximum(d.ppf(np.minimum(u, 1 - 1e-15)), 1.0)


def scalar_reference_ll(x, eta, phi, det):
    """One clone, plain loops and SciPy; P(K >= k) by enumerating all 2^T detection patterns."""
    T = len(x)
    ll = 0.0
    for t in range(T):
        mu = math.exp(eta[t])
        if x[t] > 0:
            ll += scipy_nb(x[t], mu, phi[t]) - math.log1p(-math.exp(scipy_nb(0, mu, phi[t])))
    if isinstance(det, Hurdle):
        pi = [1 / (1 + math.exp(-(det.a + det.b * (e - det.c)))) for e in eta]
        for t in range(T):
            ll += math.log(pi[t]) if x[t] > 0 else math.log(1 - pi[t])
        if det.k > 0:
            ps = 0.0
            for pat in itertools.product([0, 1], repeat=T):
                if sum(pat) >= det.k:
                    ps += math.prod(pi[t] if pat[t] else 1 - pi[t] for t in range(T))
            ll -= math.log(ps)
    return ll


def random_problem(rng, C=40, T=5, hurdle=True, k_min=2, a=0.3, b=0.8):
    eta = rng.uniform(-3, 7, (C, T))
    phi = rng.choice(PHIS[1:4], size=(C, 1)) * np.ones((C, T))
    X = np.zeros((C, T))
    for c in range(C):
        while True:
            x = stats.nbinom(phi[c], phi[c] / (phi[c] + np.exp(eta[c]))).rvs(random_state=rng)
            if (x > 0).sum() >= k_min:
                break
        X[c] = x
    det = Hurdle(a, b, log_mu_ref=1.0, k_min=k_min) if hurdle else TruncatedOnly()
    return X, eta, phi, CloneLikelihood(det)


# ----------------------------------------------------------------------------------------- stage 1
def test_nb_logpmf_matches_scipy():
    x = np.array([0, 1, 2, 5, 37, 1000, 50000])
    for e in ETAS:
        for ph in PHIS:
            ref = scipy_nb(x, math.exp(e), ph)
            np.testing.assert_allclose(counts.nb_logpmf(x, e, ph), ref, rtol=1e-9, atol=1e-9)


def test_log_p0_and_truncated_match_scipy():
    x = np.array([1, 2, 5, 37, 1000])
    for e in ETAS:
        for ph in PHIS:
            p0 = stats.nbinom(ph, ph / (ph + math.exp(e))).pmf(0)
            np.testing.assert_allclose(np.exp(counts.log_p0(e, ph)), p0, rtol=1e-9, atol=1e-300)
            if p0 < 1 - 1e-12:
                ref = scipy_nb(x, math.exp(e), ph) - np.log1p(-p0)
                np.testing.assert_allclose(counts.truncnb_logpmf(x, e, ph), ref, rtol=1e-7, atol=1e-8)


def test_truncated_pmf_sums_to_one_and_moments():
    for e, ph in [(np.log(0.3), 2.0), (np.log(5.0), 0.5), (np.log(60.0), 10.0)]:
        x = np.arange(1, 20000)
        p = np.exp(counts.truncnb_logpmf(x, e, ph))
        assert abs(p.sum() - 1) < 1e-8
        m, v = counts.truncnb_mean_var(e, ph)
        assert abs((x * p).sum() - m) < 1e-6 * max(1, m)
        assert abs((x ** 2 * p).sum() - m ** 2 - v) < 1e-5 * max(1, v)


# ----------------------------------------------------------------------------------------- stage 4a: eta-derivatives
@pytest.mark.parametrize('fn,dfn', [(counts.nb_logpmf, counts.nb_deta),
                                     (counts.truncnb_logpmf, counts.truncnb_deta)])
def test_eta_derivatives_match_finite_differences(fn, dfn):
    h = 1e-4
    for x in [1, 3, 40, 2000]:
        for e in np.linspace(-6, 11, 18):
            for ph in PHIS:
                u, H = dfn(x, e, ph)
                fd1 = (fn(x, e + h, ph) - fn(x, e - h, ph)) / (2 * h)
                fd2 = (dfn(x, e + h, ph)[0] - dfn(x, e - h, ph)[0]) / (2 * h)   # FD of the analytic score
                assert abs(u - fd1) <= 1e-5 * max(1, abs(fd1)), (x, e, ph, u, fd1)
                assert abs(H - fd2) <= 1e-5 * max(1, abs(fd2)), (x, e, ph, H, fd2)


# ----------------------------------------------------------------------------------------- stage 3
@pytest.mark.parametrize('k_min', [0, 1, 2, 3])
def test_selection_probability_matches_enumeration(k_min):
    rng = np.random.default_rng(k_min)
    det = Hurdle(-0.4, 1.1, log_mu_ref=0.5, k_min=k_min)
    eta = rng.uniform(-6, 8, (30, 5))
    got = det.log_p_selected(eta)
    for c in range(30):
        pi = det.detection_prob(eta[c])
        ps = sum(np.prod(np.where(pat, pi, 1 - pi)) for pat in itertools.product([0, 1], repeat=5)
                 if sum(pat) >= k_min)
        assert abs(got[c] - math.log(ps)) < 1e-10


@pytest.mark.parametrize('hurdle,k_min', [(False, 2), (True, 1), (True, 2), (True, 3)])
def test_vectorized_loglik_matches_scalar_reference(hurdle, k_min):
    rng = np.random.default_rng(10 + k_min)
    X, eta, phi, lik = random_problem(rng, C=25, T=5, hurdle=hurdle, k_min=k_min)
    ll = lik.loglik(X, eta, phi)
    ll2 = lik.evaluate(X, eta, phi)[0]
    for c in range(len(X)):
        ref = scalar_reference_ll(X[c], eta[c], phi[c], lik.detection)
        assert abs(ll[c] - ref) < 1e-8 * max(1, abs(ref))
        assert abs(ll2[c] - ref) < 1e-8 * max(1, abs(ref))


def test_selection_extreme_detection_probabilities():
    det = Hurdle(0.0, 1.0, k_min=3)
    eta = np.array([[40.0, 35.0, 38.0, -30.0], [-25.0, -20.0, -28.0, 30.0], [30.0, -30.0, 25.0, 0.0]])
    lp = det.log_p_selected(eta)
    assert np.all(np.isfinite(lp))
    assert lp[0] > -1e-10                                   # three near-certain detections
    ll, u, hd, low = det.evaluate(eta, eta > 0)
    assert np.all(np.isfinite(ll)) and np.all(np.isfinite(u)) and np.all(np.isfinite(hd))
    assert all(np.all(np.isfinite(sc)) and np.all(np.isfinite(v)) for sc, v in low)


@pytest.mark.parametrize('k_min', [1, 2, 3])
def test_selection_derivatives_exact_route_matches_fd(k_min):
    """Rows with small P(K >= k) take the exact Poisson-binomial route; check it against FD."""
    rng = np.random.default_rng(60 + k_min)
    det = Hurdle(-3.0, 1.0, log_mu_ref=0.0, k_min=k_min)
    eta = np.vstack([rng.uniform(-14, -5, (6, 5)), rng.uniform(2, 8, (6, 5))])   # small and large P(K >= k)
    lp = det.log_p_selected(eta)
    assert (lp < np.log(1e-3)).any() and (lp > np.log(1e-3)).any()     # both routes exercised
    R = np.zeros_like(eta, bool)
    ll, u, hd, low = det.evaluate(eta, R)
    H = hessian_dense(hd, low)
    h = 1e-5
    for t in range(5):
        e = np.zeros(5); e[t] = h
        fp, up = det.evaluate(eta + e, R)[:2]
        fm, um = det.evaluate(eta - e, R)[:2]
        np.testing.assert_allclose(u[:, t], (fp - fm) / (2 * h), rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(H[:, :, t], (up - um) / (2 * h), rtol=1e-4, atol=1e-6)


# ----------------------------------------------------------------------------------------- stage 4b: full eta- and beta-derivatives
@pytest.mark.parametrize('hurdle,k_min', [(False, 2), (True, 1), (True, 2), (True, 3)])
def test_clone_eta_gradient_and_hessian(hurdle, k_min):
    rng = np.random.default_rng(20 + k_min)
    X, eta, phi, lik = random_problem(rng, C=20, T=5, hurdle=hurdle, k_min=k_min)
    ll, u, hd, low = lik.evaluate(X, eta, phi)
    H = hessian_dense(hd, low)
    h = 1e-5
    T = X.shape[1]
    for t in range(T):
        e = np.zeros(T); e[t] = h
        fd = (lik.loglik(X, eta + e, phi) - lik.loglik(X, eta - e, phi)) / (2 * h)
        np.testing.assert_allclose(u[:, t], fd, rtol=1e-5, atol=1e-6)
        up = lik.evaluate(X, eta + e, phi)[1]
        um = lik.evaluate(X, eta - e, phi)[1]
        np.testing.assert_allclose(H[:, :, t], (up - um) / (2 * h), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(H[:, t, :], H[:, :, t], rtol=1e-12, atol=1e-12)   # symmetric


@pytest.mark.parametrize('hurdle', [False, True])
def test_beta_score_and_hessian_through_design(hurdle):
    from tcr_pipeline.model.solver import _beta_grad_hess
    rng = np.random.default_rng(30)
    X, _, phi, lik = random_problem(rng, C=15, T=6, hurdle=hurdle)
    D = time_design([0, 14, 30, 60, 120, 200], 'trend')
    off = np.log([0.8, 1.2, 1.0, 0.9, 1.3, 0.7])
    beta = np.column_stack([rng.uniform(0, 4, 15), rng.uniform(-1, 1, 15)])
    ll, g, H = _beta_grad_hess(lik, X, D, off, phi, beta)
    h = 1e-5
    for j in range(2):
        e = np.zeros(2); e[j] = h
        lp = lik.loglik(X, (beta + e) @ D.T + off, phi)
        lm = lik.loglik(X, (beta - e) @ D.T + off, phi)
        np.testing.assert_allclose(g[:, j], (lp - lm) / (2 * h), rtol=1e-5, atol=1e-6)
        gp = _beta_grad_hess(lik, X, D, off, phi, beta + e)[1]
        gm = _beta_grad_hess(lik, X, D, off, phi, beta - e)[1]
        np.testing.assert_allclose(H[:, :, j], (gp - gm) / (2 * h), rtol=1e-4, atol=1e-5)


# ----------------------------------------------------------------------------------------- stage 2: solver
def simulate_trend(rng, C, days, beta, phi, s, hurdle=None):
    D = time_design(days, 'trend')
    eta = beta @ D.T + np.log(s)
    mu = np.exp(eta)
    X = np.zeros_like(mu)
    for c in range(C):
        while True:
            if hurdle is None:
                x = stats.nbinom(phi, phi / (phi + mu[c])).rvs(random_state=rng)
            else:
                R = rng.random(len(days)) < hurdle.detection_prob(eta[c])
                x = np.where(R, sample_truncnb(rng, mu[c], phi), 0.0)
            if (x > 0).sum() >= 2:
                break
        X[c] = x
    return X, D


@pytest.mark.parametrize('use_hurdle', [False, True])
def test_solver_recovers_parameters_and_covariance_is_calibrated(use_hurdle):
    rng = np.random.default_rng(40 + use_hurdle)
    days = np.array([0, 10, 25, 40, 60, 80, 100, 130, 160, 200])
    s = np.exp(rng.normal(0, 0.3, len(days)))
    C = 1500
    beta_true = np.column_stack([rng.uniform(np.log(5), np.log(80), C), rng.normal(0, 0.4, C)])
    det = Hurdle(-0.5, 1.0, log_mu_ref=np.log(5.0), k_min=2) if use_hurdle else None
    # phi = 8: with phi = 2 and ~10 points the MLE of log(mu) has a real small-sample bias (about -CV^2/2,
    # see test_constant_mle_equals_log_mean), which would blur a test of the solver itself
    X, D = simulate_trend(rng, C, days, beta_true, 8.0, s, det)
    lik = CloneLikelihood(det)
    res = fit(lik, X, D, np.log(s), 8.0)
    ok = res.converged & res.identified
    assert ok.mean() > 0.98
    assert np.all(np.abs(res.score[ok] * res.se[ok]).max(1) < 1e-5)     # score in s.e. units
    z = (res.beta[ok] - beta_true[ok]) / res.se[ok]
    cover = (np.abs(z) < 1.96).mean(0)
    assert np.all((cover > 0.92) & (cover < 0.975)), cover
    # the MLE of the level has a small-sample bias of order 1/T (in s.e. units ~ 1/sqrt(T)); checked by hand:
    # hurdle, median z of the intercept -0.27 at T = 10 and -0.11 at T = 40. The slope is unbiased.
    assert abs(np.median(z[:, 1])) < 0.1 and abs(np.median(z[:, 0])) < 0.35, np.median(z, 0)


def test_constant_mle_equals_log_mean():
    """Constant design, equal depths, negligible P0: the truncated-NB MLE is log(mean X) (NB score equation)."""
    rng = np.random.default_rng(70)
    X = stats.nbinom(2.0, 2.0 / 202.0).rvs((3000, 10), random_state=rng).astype(float)
    X = X[(X > 0).all(1)]
    res = fit(CloneLikelihood(), X, time_design(np.arange(10), 'constant'), np.zeros(10), 2.0)
    np.testing.assert_allclose(res.beta[:, 0], np.log(X.mean(1)), atol=2e-3)


def test_solver_matches_per_clone_scipy_optimum():
    rng = np.random.default_rng(50)
    X, _, phi, lik = random_problem(rng, C=30, T=6, hurdle=True)
    D = time_design([0, 14, 30, 60, 120, 200], 'trend')
    off = np.zeros(6)
    res = fit(lik, X, D, off, phi)
    for c in range(30):
        f = lambda b: -lik.loglik(X[c:c + 1], (b @ D.T + off)[None, :], phi[c:c + 1])[0]
        best = min((optimize.minimize(f, x0, method='Nelder-Mead',
                                      options={'xatol': 1e-10, 'fatol': 1e-12, 'maxiter': 20000})
                    for x0 in (res.beta[c], np.zeros(2), np.array([2.0, 0.0]))), key=lambda r: r.fun)
        assert res.loglik[c] >= -best.fun - 1e-7


def test_solver_flags_boundary_and_rank():
    lik = CloneLikelihood()
    X = np.array([[1.0, 1.0, 1.0, 1.0], [5.0, 9.0, 7.0, 6.0]])      # all-1 truncated clone: MLE at mu -> 0
    D = time_design([0, 30, 60, 90], 'constant')
    res = fit(lik, X, D, np.zeros(4), 2.0)
    assert not res.identified[0]                                    # no finite MLE: flagged, not trusted
    assert res.converged[1] and res.identified[1]
    X1 = np.array([[0.0, 7.0, 0.0, 0.0]])                          # one detection: trend not identifiable
    res1 = fit(lik, X1, time_design([0, 30, 60, 90], 'trend'), np.zeros(4), 2.0)
    assert not res1.info_pd[0] and not res1.identified[0]
    with pytest.raises(ValueError):
        fit(lik, X, np.ones((4, 2)), np.zeros(4), 2.0)


def test_tiny_and_huge_means_are_finite():
    eta = np.array([-80.0, -40.0, -10.0, 0.0, 10.0, 30.0])
    for ph in PHIS:
        lp = counts.log_p0(eta, ph)
        assert np.all(np.isfinite(lp)) and np.all(lp <= 0)
        assert np.all(np.isfinite(counts.truncnb_logpmf(1.0, eta, ph)))
        u, h = counts.truncnb_deta(1.0, eta, ph)
        assert np.all(np.isfinite(u)) and np.all(np.isfinite(h))


def test_step_design_and_scaling():
    D = time_design([0, 30, 60, 90], ('step', 2))
    np.testing.assert_array_equal(D[:, 1], [0, 0, 1, 1])
    Dt = time_design([0, 30, 60, 90], 'trend')
    assert abs(Dt[:, 1].mean()) < 1e-12 and abs(Dt[:, 1].std() - 1) < 1e-12


def test_count_matrix_from_long_table():
    import pandas as pd
    from tcr_pipeline.utils import count_matrix
    df = pd.DataFrame({'patient': 'P', 'day': [0, 0, 30, 30, 90], 'clono': [1, 2, 1, 3, 1],
                       'count': [5, 2, 7, 1, 4], 'lib': [100., 100., 400., 400., 200.]})
    m = count_matrix(df, 'P', min_detect=2)
    np.testing.assert_array_equal(m['X'], [[5, 7, 4]])
    np.testing.assert_array_equal(m['days'], [0, 30, 90])
    assert abs(m['G'] - 200.0) < 1e-9
    np.testing.assert_allclose(m['log_s'], np.log([0.5, 2.0, 1.0]), atol=1e-12)
