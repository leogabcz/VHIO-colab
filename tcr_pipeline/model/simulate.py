"""
simulate.py — synthetic clone x sample count matrices from the model itself (for tests and calibration).

    eta_ct = log m_c + (D_t[1:] . beta_rest_c) + log s_t,     mu_ct = exp(eta_ct)
    no detection model:  X_ct ~ NB(mu_ct, phi_c)                       (zeros are NB zeros)
    Hurdle(a, b, c, k):  R_ct ~ Bernoulli(pi(eta_ct)),  X_ct | R_ct = 1 ~ NB(mu_ct, phi_c) | X > 0
Clones detected in fewer than k_min samples are dropped (the same selection the data go through).

m_c is the clone's mean count at the reference depth (s_t = 1), i.e. its frequency times G.
phi may be a scalar, an array (C,), or a function of log m_c (a frequency-dependent dispersion).
"""

import numpy as np
from scipy import stats

from tcr_pipeline.model.counts import log_p0
from tcr_pipeline.model.detection import Hurdle


def sample_truncnb(rng, mu, phi):
    """Exact draws from NB(mu, phi) | X > 0 (rejection where P0 <= 1/2, inverse transform elsewhere)."""
    mu, phi = np.broadcast_arrays(np.asarray(mu, float), np.asarray(phi, float))
    p0 = np.exp(log_p0(np.log(mu), phi))
    out = np.zeros(mu.shape)
    easy = p0 <= 0.5
    idx = np.flatnonzero(easy.ravel())
    while idx.size:
        draw = rng.negative_binomial(phi.ravel()[idx], phi.ravel()[idx] / (phi.ravel()[idx] + mu.ravel()[idx]))
        out.ravel()[idx] = draw
        idx = idx[draw == 0]
    hard = ~easy
    if hard.any():
        p = p0[hard]
        u = np.minimum(p + (1 - p) * rng.random(p.shape), 1 - 1e-15)
        out[hard] = np.maximum(stats.nbinom.ppf(u, phi[hard], phi[hard] / (phi[hard] + mu[hard])), 1.0)
    return out


def simulate_clones(rng, C, log_s, log_m, phi, detection=None, D=None, beta_rest=None, k_min=2):
    """Simulate C clones (before the k_min selection) and return the selected ones.

    log_s (T,) depth offsets; log_m (C,) levels at the reference depth; phi scalar / (C,) / callable(log_m);
    detection None (plain NB) or a Hurdle; D (T, p) design and beta_rest (C, p-1) for the non-level columns.
    Returns dict X (n, T), log_m (n,), phi (n,), eta (n, T), index (n,) of the kept clones in 0..C-1.
    """
    rng = np.random.default_rng(rng)
    log_s = np.asarray(log_s, float)
    log_m = np.broadcast_to(np.asarray(log_m, float), (C,)).copy()
    phi_c = phi(log_m) if callable(phi) else np.broadcast_to(np.asarray(phi, float), (C,))
    phi_c = np.asarray(phi_c, float)
    eta = log_m[:, None] + log_s[None, :]
    if D is not None and beta_rest is not None:
        eta = eta + np.asarray(beta_rest, float).reshape(C, -1) @ np.asarray(D, float)[:, 1:].T
    mu = np.exp(eta)
    ph = np.broadcast_to(phi_c[:, None], mu.shape)
    if detection is None:
        X = rng.negative_binomial(ph, ph / (ph + mu)).astype(float)
    elif isinstance(detection, Hurdle):
        R = rng.random(mu.shape) < detection.detection_prob(eta)
        X = np.zeros(mu.shape)
        if R.any():
            X[R] = sample_truncnb(rng, mu[R], ph[R])
    else:
        raise TypeError('detection must be None or a Hurdle')
    keep = (X > 0).sum(1) >= k_min
    return dict(X=X[keep], log_m=log_m[keep], phi=phi_c[keep], eta=eta[keep], index=np.flatnonzero(keep))


def simulate_conditional(rng, log_s, log_m, phi, detection=None, k_min=2, max_tries=2000):
    """One count vector per clone, drawn from the model CONDITIONAL on K >= k_min (redrawn until selected).

    This is the distribution the clone likelihood describes (it conditions on the selection), so it keeps the
    clone set and its abundance mix fixed. Clones that fail max_tries times are returned with keep = False.
    Returns dict X (C, T), keep (C,) bool, tries (C,).
    """
    rng = np.random.default_rng(rng)
    log_s = np.asarray(log_s, float)
    log_m = np.asarray(log_m, float)
    C, T = log_m.size, log_s.size
    phi_c = np.asarray(phi(log_m) if callable(phi) else np.broadcast_to(np.asarray(phi, float), (C,)), float)
    X = np.zeros((C, T))
    tries = np.zeros(C, int)
    todo = np.arange(C)
    while todo.size and tries[todo].min() < max_tries:
        eta = log_m[todo, None] + log_s[None, :]
        mu = np.exp(eta)
        ph = np.broadcast_to(phi_c[todo, None], mu.shape)
        if detection is None:
            x = rng.negative_binomial(ph, ph / (ph + mu)).astype(float)
        else:
            R = rng.random(mu.shape) < detection.detection_prob(eta)
            x = np.zeros(mu.shape)
            if R.any():
                x[R] = sample_truncnb(rng, mu[R], ph[R])
        tries[todo] += 1
        ok = (x > 0).sum(1) >= k_min
        X[todo[ok]] = x[ok]
        todo = todo[~ok]
        todo = todo[tries[todo] < max_tries]
    keep = (X > 0).sum(1) >= k_min
    return dict(X=X, keep=keep, tries=tries)
