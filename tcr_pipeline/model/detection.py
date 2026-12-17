"""
detection.py — detection models (block C).

A detection model returns, for a clones x samples matrix of linear predictors eta = log(mu) and the
detection indicators R = (X > 0):
    ll     (C,)     its log-likelihood contribution per clone (detection part and the selection term)
    u      (C, T)   d ll / d eta
    hdiag  (C, T)   diagonal part of d2 ll / d eta d eta'
    lowrank         list of (scale (C,), vec (C, T)): the Hessian is diag(hdiag) + sum scale * vec vec'
The low-rank form keeps the selection term's full T x T Hessian without storing C x T x T arrays.

TruncatedOnly
    Zeros carry no information and no selection term is needed: the positive-count likelihood is
    conditional on the detection pattern itself.

Hurdle(a, b, log_mu_ref, k_min)
    R_ct ~ Bernoulli(pi_ct),  logit pi_ct = a + b (eta_ct - log_mu_ref)   (pi = detection probability)
    ll_det = sum_t [R log pi + (1-R) log(1-pi)] - log P(K >= k_min),  K = sum_t R_ct (Poisson-binomial).
    Write o_t = pi_t / (1 - pi_t) = exp(z_t). Then P(K < k) = prod_t (1 - pi_t) * Q with
        k = 1: Q = 1,   k = 2: Q = 1 + e1,   k = 3: Q = 1 + e1 + e2,
    e1 = sum_t o_t, e2 = sum_{t<u} o_t o_u. With G = log P(K < k) and rho = 1 / expm1(-G):
        d(-log S)/dz_t       = rho G_t
        d2(-log S)/dz_t dz_u = rho G_tu + rho (1 + rho) G_t G_u
        G_t  = -pi_t + Q_t / Q
        G_tu = delta_tu (-pi_t (1-pi_t)) + Q_tu / Q - (Q_t / Q)(Q_u / Q)
    k = 2: Q_t = o_t,                Q_tu = delta_tu o_t
    k = 3: Q_t = o_t (1 + e1 - o_t), Q_tu = delta_tu o_t (1 + e1 - 2 o_t) + o_t o_u
    Odds are rescaled by exp(-max z) so that large detection probabilities do not overflow.
    When S = P(K >= k) is small (< S_DP), 1 - exp(G) and the G-derivatives lose precision by cancellation;
    for those clones S and the derivatives of log S are computed exactly from Poisson-binomial
    distributions with one or two samples left out (sums of positive terms only):
        dS/dpi_t = P(K_{-t} = k-1),   d2S/dpi_t dpi_u = P(K_{-tu} = k-2) - P(K_{-tu} = k-1)  (t != u).
"""

import numpy as np

S_DP = 1e-3          # below this selection probability, use the exact Poisson-binomial route


def _pb_dist(pi, kmax):
    """P(K = j), j = 0..kmax, for rows of detection probabilities (C, n); n may be 0."""
    C, n = pi.shape
    dist = np.zeros((C, kmax + 1))
    dist[:, 0] = 1.0
    for t in range(n):
        q = pi[:, [t]]
        new = dist * (1 - q)
        new[:, 1:] += dist[:, :-1] * q
        dist = new
    return dist


def _selection_exact(z, k):
    """-log S and its z-gradient and dense z-Hessian, exactly, for a few rows (C_small, T)."""
    C, T = z.shape
    pi = 1.0 / (1.0 + np.exp(-z))
    full = _pb_dist(pi, T)
    S = full[:, k:].sum(1)
    St = np.zeros((C, T))
    Stu = np.zeros((C, T, T))
    for t in range(T):
        rest = np.delete(pi, t, axis=1)
        St[:, t] = _pb_dist(rest, T)[:, k - 1]
        for u in range(t + 1, T):
            d2 = _pb_dist(np.delete(pi, [t, u], axis=1), T)
            v = (d2[:, k - 2] if k >= 2 else 0.0) - d2[:, k - 1]
            Stu[:, t, u] = Stu[:, u, t] = v
    dp = pi * (1 - pi)
    d2p = dp * (1 - 2 * pi)
    gl = St * dp / S[:, None]                                         # d log S / dz
    Hl = (Stu * dp[:, :, None] * dp[:, None, :]) / S[:, None, None]
    Hl[:, np.arange(T), np.arange(T)] += St * d2p / S[:, None]
    Hl -= gl[:, :, None] * gl[:, None, :]
    return np.log(S), -gl, -Hl


class TruncatedOnly:
    name = 'truncated'
    n_params = 0

    def evaluate(self, eta, R):
        C, T = eta.shape
        z = np.zeros((C, T))
        return np.zeros(C), z, z.copy(), []


class Hurdle:
    name = 'hurdle'
    n_params = 2

    def __init__(self, a, b, log_mu_ref=0.0, k_min=2):
        if k_min not in (0, 1, 2, 3):
            raise ValueError('k_min must be 0, 1, 2 or 3')
        self.a, self.b, self.c, self.k = float(a), float(b), float(log_mu_ref), int(k_min)

    def with_params(self, a, b):
        return Hurdle(a, b, self.c, self.k)

    def z(self, eta):
        return self.a + self.b * (eta - self.c)

    def detection_prob(self, eta):
        return 1.0 / (1.0 + np.exp(-self.z(eta)))

    def log_p_selected(self, eta):
        """log P(K >= k_min) per clone."""
        return self._selection(self.z(eta), need_derivs=False)[0]

    def _selection(self, z, need_derivs=True):
        k = self.k
        C, T = z.shape
        sp = np.logaddexp(0.0, z)                          # softplus(z) = -log(1 - pi)
        if k == 0:
            zero = np.zeros((C, T))
            return np.zeros(C), zero, zero, []
        if k == 1:
            G = -sp.sum(1)
            qv = np.zeros((C, T)); qd = np.zeros((C, T)); rank1 = None
        else:
            m = np.maximum(0.0, z.max(1, keepdims=True))
            ot = np.exp(z - m)                             # o_t e^{-m}
            em = np.exp(-m)
            e1 = ot.sum(1, keepdims=True)
            if k == 2:
                Qh = em + e1
                qv = ot / Qh
                qd = qv
                rank1 = None
                logQ = m[:, 0] + np.log(Qh[:, 0])
            else:
                e2 = (ot[:, 1:] * np.cumsum(ot, 1)[:, :-1]).sum(1, keepdims=True)   # sum_{t<u}, no cancellation
                Qh = em ** 2 + em * e1 + e2
                qv = ot * (em + e1 - ot) / Qh
                qd = ot * (em + e1 - 2 * ot) / Qh
                rank1 = ot / np.sqrt(Qh)                   # Q_tu / Q off-diagonal = rank1_t rank1_u
                logQ = 2 * m[:, 0] + np.log(Qh[:, 0])
            G = -sp.sum(1) + logQ
        with np.errstate(divide='ignore', invalid='ignore'):
            logS = np.log(-np.expm1(G))
        small = ~(logS > np.log(S_DP))
        if small.any():
            pi_s = 1.0 / (1.0 + np.exp(-z[small]))
            logS[small] = np.log(_pb_dist(pi_s, T)[:, k:].sum(1))
        if not need_derivs:
            return logS, None, None, None
        pi = 1.0 / (1.0 + np.exp(-z))
        with np.errstate(divide='ignore'):
            rho = (1.0 / np.expm1(-G))[:, None]
        rho[small] = 0.0                                  # replaced by the exact route below
        Gv = -pi + qv
        u = rho * Gv                                       # d(-log S)/dz
        hdiag = rho * (-pi * (1 - pi) + qd)
        low = [(-rho[:, 0], qv), (rho[:, 0] * (1 + rho[:, 0]), Gv)]
        if rank1 is not None:
            low.append((rho[:, 0], rank1))
        if small.any():                                   # exact route: dense Hessian as eigen-terms
            rows = np.flatnonzero(small)
            _, ge, He = _selection_exact(z[rows], k)
            u[rows] = ge
            hdiag[rows] = 0.0
            low = [(np.where(small, 0.0, sc), v) for sc, v in low]
            vals, vecs = np.linalg.eigh(He)
            for i in range(T):
                sc = np.zeros(C); vec = np.zeros((C, T))
                sc[rows] = vals[:, i]; vec[rows] = vecs[:, :, i]
                low.append((sc, vec))
        return logS, u, hdiag, low

    def grad_params(self, eta, R):
        """d ll_det / d(a, b) per clone at fixed eta (C, 2); ll_det includes -log P(K >= k_min).

        With g_t = d ll_det / d z_t = (R_t - pi_t) + d(-log S)/d z_t:  d/da = sum_t g_t,
        d/db = sum_t g_t (eta_t - log_mu_ref). At the per-clone MLE of beta this is also the gradient of the
        profile log-likelihood (envelope theorem), which the joint (a, b) fit uses.
        """
        z = self.z(eta)
        pi = 1.0 / (1.0 + np.exp(-z))
        g = R.astype(float) - pi
        if self.k > 0:
            g = g + self._selection(z)[1]
        return np.column_stack([g.sum(1), (g * (eta - self.c)).sum(1)])

    def evaluate(self, eta, R):
        b = self.b
        z = self.z(eta)
        R = R.astype(float)
        ll = (R * -np.logaddexp(0.0, -z) + (1 - R) * -np.logaddexp(0.0, z)).sum(1)
        pi = 1.0 / (1.0 + np.exp(-z))
        u = b * (R - pi)
        hdiag = -b ** 2 * pi * (1 - pi)
        logS, us, hs, low = self._selection(z)
        ll = ll - logS
        u = u + b * us
        hdiag = hdiag + b ** 2 * hs
        low = [(b ** 2 * s, v) for s, v in low]
        return ll, u, hdiag, low
