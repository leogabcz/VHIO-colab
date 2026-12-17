"""
counts.py — count distributions on the log-mean scale (block B).

Every function takes the linear predictor eta = log(mu) (broadcastable arrays) and the NB size phi
(Var = mu + mu^2 / phi; small phi = noisy), and returns per-observation values. Derivatives are with
respect to eta, so the chain rule to the per-clone parameters is d eta / d beta = design row.

    NB:                 l = lgamma(x+phi) - lgamma(phi) - lgamma(x+1) + phi log(phi/(phi+mu)) + x log(mu/(phi+mu))
    positive-truncated: l_tr = l - log(1 - P0),   P0 = (phi/(phi+mu))^phi

Derivatives (A = d log P0 / d eta, r = P0 / (1 - P0)):
    d l / d eta      =  phi (x - mu) / (phi + mu)
    d2 l / d eta2    = -phi mu (x + phi) / (phi + mu)^2
    A                = -phi mu / (phi + mu),     A' = -phi^2 mu / (phi + mu)^2
    d log(1-P0)      = -r A,                      d2 log(1-P0) = -(r (1 + r) A^2 + r A')
"""

import numpy as np
from scipy.special import gammaln


def _log_phi_plus_mu(eta, phi):
    return np.logaddexp(np.log(phi), eta)


def log_p0(eta, phi):
    """log P(X = 0) = -phi log(1 + mu/phi) under NB(mu = exp(eta), phi); accurate for tiny and huge mu."""
    lr = eta - np.log(phi)                                   # log(mu / phi)
    small = lr < 0
    with np.errstate(over='ignore'):
        return np.where(small, -phi * np.log1p(np.exp(np.minimum(lr, 0.0))),
                        -phi * (np.logaddexp(0.0, lr)))


def log_1m_p0(eta, phi):
    """log P(X > 0), stable for P0 close to 0 or 1."""
    return np.log(-np.expm1(log_p0(eta, phi)))


def nb_logpmf(x, eta, phi):
    lpm = _log_phi_plus_mu(eta, phi)
    return (gammaln(x + phi) - gammaln(phi) - gammaln(x + 1)
            + phi * (np.log(phi) - lpm) + x * (eta - lpm))


def nb_deta(x, eta, phi):
    """First and second derivative of the NB log-pmf with respect to eta."""
    mu = np.exp(eta)
    w = phi / (phi + mu)
    return w * (x - mu), -w * mu * (x + phi) / (phi + mu)


def _r_and_A(eta, phi):
    mu = np.exp(eta)
    lp0 = log_p0(eta, phi)
    with np.errstate(over='ignore'):
        r = 1.0 / np.expm1(-lp0)                  # P0 / (1 - P0); -> 0 when P0 underflows
    A = -phi * mu / (phi + mu)
    dA = -phi ** 2 * mu / (phi + mu) ** 2
    return r, A, dA


def truncnb_logpmf(x, eta, phi):
    """log P(X = x | X > 0); only meaningful for x >= 1."""
    return nb_logpmf(x, eta, phi) - log_1m_p0(eta, phi)


def truncnb_deta(x, eta, phi):
    """First and second derivative of the positive-truncated NB log-pmf with respect to eta."""
    u, h = nb_deta(x, eta, phi)
    r, A, dA = _r_and_A(eta, phi)
    return u + r * A, h + r * (1 + r) * A ** 2 + r * dA


def truncnb_mean_var(eta, phi):
    """E[X | X > 0] and Var[X | X > 0]."""
    mu = np.exp(eta)
    q = -np.expm1(log_p0(eta, phi))               # 1 - P0
    m = mu / q
    ex2 = (mu + mu ** 2 / phi + mu ** 2) / q
    return m, ex2 - m ** 2
