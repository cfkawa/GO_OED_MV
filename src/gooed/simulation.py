"""Forward simulation of (discrepancy, learning observation) pairs.

The forward-simulation estimators (likelihood kernel, kernel mixture, BA) need
only pairs (Z, Y) drawn jointly: theta from the prior, Y = G(theta, xi) + eps
from the learning model, and Z from the validation discrepancy at theta.

Pools use common random numbers. The parameter draws and the standardized
noise of a pool come from named streams that do not depend on the design, so
every design sees the same theta and eps, and a smaller pool is a prefix of a
larger one with the same role.

``sobol_prior_bank`` gives the scrambled Sobol prior points behind the
finite-mixture approximation of the marginal density of Y.

Library module used by the estimator comparison and the example scripts; a pool of
65,536 pairs takes a fraction of a second.
"""
from __future__ import annotations

import copy

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc, truncnorm

from .discrepancies import discrepancy, discrepancy_from_stats
from .rng import named_rng


def forward_pool(model, design, n: int, seed: int, role: str, reference=None,
                 metric: str = 'kl', *, cache=None) -> dict:
    """Simulate ``n`` forward pairs for one design.

    ``role`` names the pool (the study uses 'train', 'tune', 'evaluation' and,
    for the outcomes of the posterior Monte Carlo estimator, 'original-outer');
    the streams are ``(seed, model.name, role, 'theta')`` and
    ``(seed, model.name, role, 'noise')``. The discrepancy defaults to the
    KL discrepancy against the model's reference.

    Returns a dict with ``theta`` (n, dim), ``means`` = G(theta, xi),
    ``noise`` (standard normal), ``y`` = means + noise_sd * noise, and ``z``.
    An optional ``ForwardPoolCache`` reuses the design-independent arrays.
    """
    if cache is not None:
        return cache.pool(model, design, n, seed, role, reference, metric)
    theta = model.sample_prior(n, named_rng(seed, model.name, role, 'theta'))
    means = model.learning_mean(theta, design)
    noise = named_rng(seed, model.name, role, 'noise').normal(size=n)
    y = means+model.noise_sd*noise
    reference = model.default_reference if reference is None else reference
    z = discrepancy(model, theta, reference, metric)
    return dict(theta=theta, z=z, y=y, means=means, noise=noise)


class ForwardPoolCache:
    """Design-independent banks for one model and repetition seed.

    Banks are keyed by role and sample count; discrepancies additionally by
    reference and metric. Learning responses are always recomputed at the
    requested design. Cached arrays are read-only. Use one cache per budget
    when measuring the cost of that budget independently.
    """

    def __init__(self, model, seed: int):
        self.model, self.seed = model, seed
        self.config = copy.deepcopy(model.config)
        self.banks = {}
        self.validation_evaluations = 0

    def pool(self, model, design, n, seed, role, reference=None, metric='kl'):
        if model is not self.model or seed != self.seed or model.config != self.config:
            raise ValueError('A forward cache requires its original model configuration and seed.')
        key = (role, n)
        if key not in self.banks:
            theta = model.sample_prior(n, named_rng(seed, model.name, role, 'theta'))
            noise = named_rng(seed, model.name, role, 'noise').normal(size=n)
            mu, sd = model.validation_stats(theta)
            for a in (theta, noise, mu, sd):
                a.setflags(write=False)
            self.banks[key] = dict(theta=theta, noise=noise, mu=mu, sd=sd, scores={})
            self.validation_evaluations += n
        bank = self.banks[key]
        ref = np.asarray(model.default_reference if reference is None else reference, dtype=float)
        score_key = (metric, ref.shape, ref.tobytes())
        if score_key not in bank['scores']:
            z = discrepancy_from_stats(bank['mu'], bank['sd'], ref, metric)
            z.setflags(write=False)
            bank['scores'][score_key] = z
        means = model.learning_mean(bank['theta'], design)
        return dict(theta=bank['theta'], noise=bank['noise'], z=bank['scores'][score_key],
                    means=means, y=means+model.noise_sd*bank['noise'])


def sobol_prior_bank(model, n: int, seed: int) -> np.ndarray:
    """``n`` scrambled Sobol points (n a power of two) mapped to the prior.

    Uniform points are mapped through the inverse prior CDF coordinate by
    coordinate (Gaussian or positive-truncated Gaussian).
    """
    if n < 2 or int(np.log2(n)) != np.log2(n):
        raise ValueError('The Sobol count must be a power of two.')
    u = qmc.Sobol(model.dim, scramble=True, bits=52, seed=int(seed)).random_base2(int(np.log2(n)))
    if np.any((u <= 0) | (u >= 1)):
        raise FloatingPointError('A Sobol point hit a distribution endpoint.')
    kind = model.config['prior_kind']
    if kind == 'gaussian':
        return model.prior_mean+model.prior_scale*ndtri(u)
    if kind == 'positive_gaussian':
        return truncnorm.ppf(u, -model.prior_mean/model.prior_scale, np.inf,
                             loc=model.prior_mean, scale=model.prior_scale)
    raise ValueError(kind)
