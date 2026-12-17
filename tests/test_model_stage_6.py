"""
Stage 6 of the NB model rebuild: does the dispersion fit recover the truth when the data come from the model?
  - simulate_conditional: every clone selected, depths and abundances kept
  - dispersion_recovery on a donor-like design: orth unbiased, no adjustment biased; (a, b) close
  - bias_correct_trend moves the trend towards the truth near the abundance floor
Run:  pytest -q tests/test_model_stage_6.py      (about two minutes)
"""

import numpy as np
import pytest

from tcr_pipeline.model import Hurdle, simulate
from tcr_pipeline.model.dispersion import fit_dispersion
from tcr_pipeline.model.calibration import dispersion_recovery, summarize_recovery, bias_correct_trend


def test_simulate_conditional_selects_every_clone():
    rng = np.random.default_rng(0)
    log_s = np.array([-0.2, 0.0, 0.3, -0.1])
    lm = rng.uniform(np.log(0.1), np.log(100), 3000)
    for det in (None, Hurdle(0.0, 0.5, np.log(5), 2)):
        sim = simulate.simulate_conditional(rng, log_s, lm, 2.0, det, k_min=2)
        assert sim['keep'].mean() > 0.99
        assert np.all(((sim['X'] > 0).sum(1) >= 2)[sim['keep']])
        # abundant clones: positive counts scale with exp(log m + log s)
        big = lm > np.log(50)
        ratio = sim['X'][big].mean(0) / np.exp(log_s)
        assert np.ptp(np.log(ratio)) < 0.15


@pytest.fixture(scope='module')
def donor_like():
    rng = np.random.default_rng(2)
    T, G = 5, 6e6
    log_s = rng.normal(0, 0.3, T); log_s -= log_s.mean()
    true_phi = lambda lm: np.exp(0.15 + 0.3 * np.maximum(lm - np.log(30), 0))
    det = Hurdle(0.35, 0.2, np.log(1e-5 * G), 2)
    lm = np.log(0.3) + rng.exponential(1.5, 120000)
    sim = simulate.simulate_clones(rng, 120000, log_s, lm, true_phi, det)
    f = fit_dispersion(sim['X'][:30000], log_s, Hurdle(0.0, 0.5, det.c, 2), G=G)
    return f, log_s, true_phi


def test_flat_recovery_orth_unbiased_none_biased(donor_like):
    f, log_s, _ = donor_like
    s = summarize_recovery(dispersion_recovery(f, log_s, n_rep=2, truth='flat', max_clones=20000))
    assert abs(s['common orth (% bias)']) < 6, s
    assert s['common none (% bias)'] > 25, s
    assert abs(s['a error']) < 0.1 and abs(s['b error']) < 0.05, s


def test_trend_recovery_and_bias_correction(donor_like):
    f, log_s, true_phi = donor_like
    s = summarize_recovery(dispersion_recovery(f, log_s, n_rep=2, truth='trend', max_clones=20000))
    assert abs(s['trend at m=100 (% bias)']) < 6 and abs(s['trend at m=1000 (% bias)']) < 6, s
    assert abs(s['trend at m=5 (% bias)']) < 25, s
    tr_bc, tab = bias_correct_trend(f, log_s, n_rep=2, max_clones=20000)
    u = np.log(np.array([5.0, 20.0, 100.0]))
    err_raw = np.abs(np.log(f.phi_at(u) / true_phi(u)))
    err_bc = np.abs(np.log(tr_bc(u) / true_phi(u)))
    assert err_bc[0] < err_raw[0], (err_raw, err_bc)
    # the correction removes the bias, not the sampling error of the original fit (30 000 clones here)
    assert err_bc[0] < 0.2 and np.all(err_bc[1:] < 0.1), (err_raw, err_bc)
