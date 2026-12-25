"""Gaussian kernel density estimate of a scalar sample, used by the posterior
Monte Carlo estimator (prior and posterior densities of the validation
discrepancy Z or of sqrt(Z)).

The bandwidth is Scott's rule, h = bandwidth_factor * n^(-1/5) * SD (the
paper uses bandwidth_factor = 1, i.e. Scott's rule itself). With
``reflect=True`` the estimate is reflected at zero, f(x) + f(-x) for x >= 0,
so that it integrates to one on the half-line where the discrepancy lives.

Densities are evaluated with SciPy's compiled all-centers sum. Where that sum
underflows (far tails) or is not finite, the log density is recomputed with a
log-sum-exp over the centers, so no log density is floored.

Library module used by ``gooed.estimators.posterior_mc``; evaluating 1,024
points against 1,024 centers takes milliseconds.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from scipy.stats import gaussian_kde


class GaussianKDE:
    """Scalar Gaussian KDE with Scott bandwidth and optional reflection at zero.

    ``bandwidth_factor`` multiplies Scott's factor n^(-1/5); the kernel SD is
    bandwidth_factor * n^(-1/5) * (sample SD). It is not the bandwidth itself.
    """

    def __init__(self, values, bandwidth_factor: float = 1., reflect: bool = False):
        a = np.asarray(values, float)
        if a.ndim == 1:
            a = a[:, None]
        if a.ndim != 2 or a.shape[1] != 1:
            raise ValueError('GaussianKDE takes a scalar sample.')
        self.n = len(a)
        self.reflect = reflect
        if self.n <= 2 or not np.isfinite(a).all():
            raise ValueError('Insufficient or invalid KDE samples.')
        if reflect and np.any(a < 0):
            raise ValueError('Reflection at zero requires nonnegative samples.')
        self.values = a.copy()
        cov = np.atleast_2d(np.cov(a, rowvar=False))
        try:
            self.chol = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as exc:
            raise ValueError('Singular (constant) KDE sample.') from exc
        # Scott's factor n^(-1/(d+4)) with d = 1.
        self.h = bandwidth_factor*self.n**(-1/5)
        if not np.isfinite(self.h) or self.h <= 0:
            raise ValueError('A positive bandwidth factor is required.')
        self.chol *= self.h
        # Whitened centers and log normalizer for the log-sum-exp evaluation.
        self.centers = np.linalg.solve(self.chol, a.T).T
        self.norm = np.log(self.n)+.5*np.log(2*np.pi)+np.log(np.diag(self.chol)).sum()
        # The compiled evaluator gets the sample itself (not the whitened
        # centers), which avoids an extra rounding step.
        self._compiled = gaussian_kde(self.values[:, 0], bw_method=self.h)
        self.last_fallback_count = 0

    def logpdf(self, values, chunk: int = 256) -> np.ndarray:
        """Log density at each query point (-inf below zero when reflected)."""
        a = np.asarray(values, float)
        if a.ndim == 1:
            a = a[:, None]
        if a.ndim != 2 or a.shape[1] != 1:
            raise ValueError('KDE query dimension mismatch.')
        if not np.isfinite(a).all():
            return self._logpdf_stable(a, chunk)
        query = a[:, 0]
        density = self._compiled.evaluate(query)
        if self.reflect:
            density += self._compiled.evaluate(-query)
        support = query >= 0 if self.reflect else np.ones(len(query), dtype=bool)
        fallback = support & ((density <= np.finfo(float).tiny) | (~np.isfinite(density)))
        ordinary = support & ~fallback
        result = np.full(len(query), -np.inf)
        result[ordinary] = np.log(density[ordinary])
        if fallback.any():
            result[fallback] = self._logpdf_stable(a[fallback], chunk)
        self.last_fallback_count = int(fallback.sum())
        return result

    def _logpdf_stable(self, values, chunk=256):
        """Log-sum-exp over all centers, for tails where the density underflows."""
        a = np.asarray(values, float)
        if a.ndim == 1:
            a = a[:, None]
        z = np.linalg.solve(self.chol, a.T).T
        result = []
        for start in range(0, len(z), chunk):
            v = z[start:start+chunk]
            sq = np.sum((v[:, None, :]-self.centers[None, :, :])**2, axis=2)
            log = logsumexp(-.5*sq, axis=1)-self.norm
            if self.reflect:
                reflected = logsumexp(-.5*(v[:, 0, None]+self.centers[None, :, 0])**2, axis=1)-self.norm
                log = np.logaddexp(log, reflected)
                log = np.where(a[start:start+chunk, 0] >= 0, log, -np.inf)
            result.append(log)
        return np.concatenate(result)
