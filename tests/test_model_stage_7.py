"""
Stage 7 of the NB model rebuild: per-clone LR tests and the donor phi pool (block E), LODO driver.
  - helpers: BH, Cauchy combination, GC lambda
  - PooledPhi: min / mean / joint, frequency vs count scale
  - test_subject: calibrated under the null when the model is right, powerful against real trends and steps,
    non-identified H1 fits are not tested
Run:  pytest -q tests/test_model_stage_7.py      (about a minute)
"""

import numpy as np
import pytest
from scipy import stats

from tcr_pipeline.model import Hurdle, TruncatedOnly, simulate, time_design
from tcr_pipeline.model.dispersion import PhiTrend, DispersionFit
from tcr_pipeline.model import lrt
from tcr_pipeline.model.lrt import bh, cauchy_combine, gc_lambda, PooledPhi


def test_bh_matches_hand_computation():
    p = np.array([0.01, 0.04, 0.03, 0.2, np.nan])
    q = bh(p)
    # sorted 0.01, 0.03, 0.04, 0.2 -> 0.04, 0.0533, 0.0533, 0.2
    np.testing.assert_allclose(q[:4], [0.04, 0.16 / 3, 0.16 / 3, 0.2])
    assert np.isnan(q[4])


def test_cauchy_combination_properties():
    rng = np.random.default_rng(0)
    p = rng.random(200000)
    np.testing.assert_allclose(cauchy_combine(p, p), p, rtol=1e-6, atol=1e-12)
    c = cauchy_combine(rng.random(200000), rng.random(200000))
    assert abs((c < 0.05).mean() - 0.05) < 0.003                       # uniform under independence
    np.testing.assert_allclose(cauchy_combine(np.array([0.3]), np.array([np.nan])), [0.3])
    assert abs(gc_lambda(rng.random(100000)) - 1) < 0.03


def _fake_fit(theta, G, xr=(-5.0, 12.0)):
    tr = PhiTrend(knots=np.array([0.0, 1.0]), theta=np.array(theta, float), x_range=xr, log_phi_range=(-5, 5), df=1)
    return DispersionFit(detection=TruncatedOnly(), phi_common=1.0, phi_common_by_adjust={}, trend=tr, binned=None,
                         log_m=None, identified=None, used=None, grid=None, phi_likelihood='conditional',
                         adjust='orth', mean_def='model', min_mean=5.0, G=G)


def test_pooled_phi_min_mean_and_scales():
    f1, f2 = _fake_fit([0.0, 0.2], 1e6), _fake_fit([0.5, 0.2], 1e7)
    lm = np.log(np.array([10.0, 1000.0]))
    lp1, lp2 = f1.trend.log_phi(lm), f2.trend.log_phi(lm)
    np.testing.assert_allclose(PooledPhi({'a': f1, 'b': f2}, 'min', 'm').log_phi(lm), np.minimum(lp1, lp2))
    np.testing.assert_allclose(PooledPhi({'a': f1, 'b': f2}, 'mean', 'm').log_phi(lm), (lp1 + lp2) / 2)
    # frequency scale: a subject of depth G is compared at the same f, i.e. at m_d = m * G_d / G
    G = 2e6
    exp = np.minimum(f1.trend.log_phi(lm + np.log(1e6 / G)), f2.trend.log_phi(lm + np.log(1e7 / G)))
    np.testing.assert_allclose(PooledPhi({'a': f1, 'b': f2}, 'min', 'f').log_phi(lm, G), exp)
    with pytest.raises(ValueError):
        PooledPhi({'a': f1}, 'min', 'f').log_phi(lm)


@pytest.fixture(scope='module')
def null_subject():
    rng = np.random.default_rng(5)
    T = 5
    days = np.array([0.0, 30, 60, 100, 160])
    log_s = rng.normal(0, 0.3, T); log_s -= log_s.mean()
    phi_fn = lambda lm: np.exp(0.15 + 0.3 * np.maximum(np.asarray(lm) - np.log(30), 0))
    det = Hurdle(0.4, 0.2, np.log(60.0), 2)
    lm = np.log(0.5) + rng.exponential(1.5, 60000)
    sim = simulate.simulate_clones(rng, 60000, log_s, lm, phi_fn, det)
    return sim['X'][:20000], log_s, days, phi_fn, det


@pytest.mark.parametrize('hurdle', [True, False])
def test_null_calibration_when_model_is_right(null_subject, hurdle):
    X, log_s, days, phi_fn, det = null_subject
    res, _ = lrt.test_subject(X, log_s, days, phi_fn, detection=det.with_params(0.0, 0.5) if hurdle else None)
    for col in ('p_trend', 'p_step', 'p_comb'):
        p = res[col].dropna()
        assert len(p) > 2000
        assert (p < 0.05).mean() < 0.06, (col, (p < 0.05).mean())
        assert (bh(p) < 0.1).sum() <= 2
    # H1 not identified -> not tested
    assert res.loc[~res.identified1, 'p_trend'].isna().all()


def test_power_against_trend_and_step():
    rng = np.random.default_rng(6)
    days = np.array([0.0, 30, 60, 100, 160, 200])
    T = days.size
    log_s = np.zeros(T)
    C = 2000
    lm = rng.uniform(np.log(30), np.log(300), C)
    D = time_design(days, 'trend')
    slope = np.where(np.arange(C) < C // 2, 1.0, 0.0)               # half the clones: +1 log unit per SD of time
    sim = simulate.simulate_clones(rng, C, log_s, lm, 3.0, None, D=D, beta_rest=slope[:, None], k_min=2)
    res, _ = lrt.test_subject(sim['X'], log_s, days, 3.0)
    moving = slope[sim['index']] > 0
    assert (res.loc[moving, 'p_trend'] < 0.01).mean() > 0.9
    assert (res.loc[~moving, 'p_trend'] < 0.05).mean() < 0.07
    # a step (x 8 after the 3rd sample) is found by the step test at the right split
    Ds = time_design(days, ('step', 3))
    sim2 = simulate.simulate_clones(rng, 500, log_s, rng.uniform(np.log(30), np.log(300), 500), 3.0, None,
                                    D=Ds, beta_rest=np.full((500, 1), np.log(8.0)), k_min=2)
    r2, _ = lrt.test_subject(sim2['X'], log_s, days, 3.0)
    assert (r2['p_step'] < 0.05).mean() > 0.9
    assert (r2['step_k'] == 3).mean() > 0.8
