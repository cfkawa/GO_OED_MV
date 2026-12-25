"""Validation discrepancies between two univariate Gaussian distributions.

The validation discrepancy Z compares the reference distribution
N(mu_ref, s_ref^2) with the validation prediction N(mu(theta), s(theta)^2):

* ``kl``: Kullback-Leibler divergence KL(reference || prediction), the default
  discrepancy in all examples;
* ``area``: area between the two CDFs (1-Wasserstein distance), used in the
  mean-and-variance example;
* ``ks``: Kolmogorov(-Smirnov) distance, the largest CDF difference, used in
  the mean-and-variance example;
* ``signed``: mu(theta) - mu_ref, the signed discrepancy of the
  linear-Gaussian example.

All are closed forms; no validation data are simulated. Library module
(``from gooed.discrepancies import discrepancy``); the Kolmogorov distance
loops over its inputs (about 0.5 s per 10^5 values); the others are vectorized.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

METRICS = ('kl', 'area', 'ks', 'signed')


def _arguments(ref_mu, ref_sd, mu, sd):
    arrays = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (ref_mu, ref_sd, mu, sd)))
    if any(np.any(~np.isfinite(x)) for x in arrays):
        raise ValueError('Gaussian arguments must be finite.')
    if np.any(arrays[1] <= 0) or np.any(arrays[3] <= 0):
        raise ValueError('Gaussian standard deviations must be strictly positive.')
    return arrays


def gaussian_kl(ref_mu, ref_sd, mu, sd):
    """KL(N(ref_mu, ref_sd^2) || N(mu, sd^2))."""
    r, s, m, t = _arguments(ref_mu, ref_sd, mu, sd)
    # With x = (s/t)^2 - 1, KL = (x - log(1 + x) + ((m - r)/t)^2) / 2. log1p is
    # accurate near matched variances; far from them x can round to -1 for a
    # finite ratio, so the logarithm is then taken from the SDs directly.
    ratio = s/t
    x = ratio*ratio-1
    near = np.abs(x) < .5
    logarithm = 2*(np.log(s)-np.log(t))
    logarithm = np.where(near, np.log1p(np.where(near, x, 0.)), logarithm)
    return .5*(x-logarithm+((m-r)/t)**2)


def gaussian_area(ref_mu, ref_sd, mu, sd):
    """Area between the CDFs, E|delta_mu + delta_sd * N(0, 1)| (folded normal mean)."""
    r, s, m, t = _arguments(ref_mu, ref_sd, mu, sd)
    a = np.abs(m-r)
    b = np.abs(t-s)
    safe = np.where(b > 0, b, 1.)
    x = a/safe
    folded = b*np.sqrt(2/np.pi)*np.exp(-.5*x*x)+a*(2*ndtr(x)-1)
    return np.where(b > 0, folded, a)


def gaussian_ks(ref_mu, ref_sd, mu, sd):
    """Kolmogorov distance, evaluated at the intersections of the two densities.

    The roots are computed in units of the reference SD, which avoids
    cancellation at the thermal temperature scale. Equal variances have the
    single intersection at the midpoint of the means.
    """
    r, s, m, t = _arguments(ref_mu, ref_sd, mu, sd)
    shape = r.shape
    delta = ((m-r)/s).ravel()
    ratio = (t/s).ravel()
    answer = np.empty(len(delta))
    for i, (dm, rt) in enumerate(zip(delta, ratio)):
        if rt == 1:
            answer[i] = 2*ndtr(abs(dm)/2)-1
            continue
        # Equal densities at x (reference units):
        # (1 - rt^2) x^2 - 2 dm x + dm^2 + 2 rt^2 log(rt) = 0.
        a = 1-rt*rt
        b = -2*dm
        c = dm*dm+2*rt*rt*np.log(rt)
        discriminant = b*b-4*a*c
        if discriminant < 0:
            # Only a rounding-level negative discriminant is accepted.
            if discriminant < -1e-12*(b*b+abs(4*a*c)+1):
                raise FloatingPointError('Gaussian density intersection has no real roots.')
            discriminant = 0.
        sq = np.sqrt(discriminant)
        # Numerically stable quadratic roots.
        q = -.5*(b+np.copysign(sq, b))
        roots = np.array([q/a, c/q]) if q != 0 else np.array([-b/(2*a)])
        answer[i] = np.max(np.abs(ndtr(roots)-ndtr((roots-dm)/rt)))
    return answer.reshape(shape)


def discrepancy(model, theta, reference, metric: str = 'kl') -> np.ndarray:
    """Validation discrepancy of each parameter row against a reference.

    ``reference`` is ``[mean, sd]`` or one such row per parameter row.
    """
    mu, sd = model.validation_stats(theta)
    return discrepancy_from_stats(mu, sd, reference, metric)


def discrepancy_from_stats(mu, sd, reference, metric: str = 'kl') -> np.ndarray:
    """Evaluate a discrepancy from already computed Gaussian validation outputs."""
    reference = np.asarray(reference, dtype=float)
    if reference.ndim not in (1, 2) or reference.shape[-1] != 2:
        raise ValueError('reference must have shape (2,) or (n, 2).')
    ref_mu, ref_sd = reference[..., 0], reference[..., 1]
    if metric == 'signed':
        _arguments(ref_mu, ref_sd, mu, sd)
        return mu-ref_mu
    functions = {'kl': gaussian_kl, 'area': gaussian_area, 'ks': gaussian_ks}
    if metric not in functions:
        raise ValueError(f'Unknown discrepancy {metric!r}; choose from {METRICS}.')
    return functions[metric](ref_mu, ref_sd, mu, sd)
