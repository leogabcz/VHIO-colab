"""
likelihood.py — the complete per-clone likelihood (count part + detection part + selection term).

    l_c(eta) = sum_{t: X_ct > 0} log P_trNB(X_ct; eta_ct, phi_ct)  +  detection.ll_c(eta, R_c)

The model is responsible for the whole clone likelihood, including the conditioning event, so the
solver and the tests never add selection corrections themselves.
"""

import numpy as np

from tcr_pipeline.model import counts
from tcr_pipeline.model.detection import TruncatedOnly, Hurdle


class CloneLikelihood:
    def __init__(self, detection=None):
        self.detection = TruncatedOnly() if detection is None else detection

    @property
    def name(self):
        return self.detection.name

    def _parts(self, X, eta, phi):
        X = np.asarray(X, float)
        phi = np.broadcast_to(np.asarray(phi, float), X.shape) if np.ndim(phi) else np.full(X.shape, float(phi))
        pos = X > 0
        xs = np.where(pos, X, 1.0)                    # placeholder value where not detected (masked out)
        return X, phi, pos, xs

    def loglik(self, X, eta, phi):
        """Per-clone log-likelihood (C,)."""
        X, phi, pos, xs = self._parts(X, eta, phi)
        ll = np.where(pos, counts.truncnb_logpmf(xs, eta, phi), 0.0).sum(1)
        if isinstance(self.detection, Hurdle):
            z = self.detection.z(eta)
            ll = ll + (pos * -np.logaddexp(0.0, -z) + (~pos) * -np.logaddexp(0.0, z)).sum(1)
            ll = ll - self.detection.log_p_selected(eta)
        return ll

    def evaluate(self, X, eta, phi):
        """Per-clone log-likelihood and its derivatives with respect to eta.

        Returns ll (C,), u (C,T), hdiag (C,T), lowrank [(scale (C,), vec (C,T)), ...];
        Hessian = diag(hdiag) + sum scale * vec vec'.
        """
        X, phi, pos, xs = self._parts(X, eta, phi)
        ll = np.where(pos, counts.truncnb_logpmf(xs, eta, phi), 0.0).sum(1)
        du, dh = counts.truncnb_deta(xs, eta, phi)
        u = np.where(pos, du, 0.0)
        hdiag = np.where(pos, dh, 0.0)
        dll, du2, dh2, low = self.detection.evaluate(eta, pos)
        return ll + dll, u + du2, hdiag + dh2, low

    def grad_detection(self, X, eta):
        """d l_c / d(detection parameters) at fixed eta, (C, n_params); the count part does not depend on them."""
        if not isinstance(self.detection, Hurdle):
            return np.zeros((np.shape(X)[0], 0))
        return self.detection.grad_params(eta, np.asarray(X) > 0)


def hessian_dense(hdiag, low):
    """C x T x T Hessian from the diagonal + low-rank form (for tests and small problems)."""
    H = np.einsum('ct,tu->ctu', hdiag, np.eye(hdiag.shape[1]))
    for s, v in low:
        H = H + s[:, None, None] * v[:, :, None] * v[:, None, :]
    return H
