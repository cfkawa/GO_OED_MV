"""Posterior Monte Carlo estimator of the validation EIG.

For each hypothetical learning outcome y_i the estimator computes
E[log p(Z | y_i) - log p(Z)] under the posterior, where both densities of the
validation discrepancy Z are kernel density estimates:

1. ``posterior_bank`` draws a prior bank (for the prior density of Z) and runs
   the posterior sampler for every outcome (``gooed.mcmc.sample_posterior``).
2. ``posterior_mc_estimate`` maps the draws through the target (Z or sqrt(Z)),
   fits reflected Gaussian KDEs and cross-fits: chains (0, 1) fit the density
   evaluated at chains (2, 3) and vice versa,
   u_i = [mean_b(log f_a - log p0) + mean_a(log f_b - log p0)] / 2,
   and the estimate is the mean of u_i over outcomes.

Outcomes whose sampled parameters or target values fail the convergence
checks (R-hat > 1.01 or bulk ESS < 100) are flagged but kept.

Runtime is dominated by the KDE evaluations (the prior KDE has ``n_prior``
centers): at the medium budget of the estimator-accuracy study, 15-35 s per
design and KDE coordinate on one core, while the sampling takes 0.2-3 s.
"""
from __future__ import annotations

import time
import hashlib

import numpy as np

from ..kde import GaussianKDE
from ..mcmc import diagnostics, sample_posterior


class PriorKDECache:
    """Prior KDEs keyed by sample contents, target identity, and KDE settings.

    ``target_key`` must identify the model, reference, and score coordinate.
    Hashing the samples also separates different seeds and prior-bank sizes.
    This cache never holds posterior KDEs or consumes random numbers.
    """

    def __init__(self):
        self.fits = {}
        self.fit_count = 0

    def get(self, prior, target, target_key, bandwidth_factor=1., reflect=True):
        a = np.ascontiguousarray(prior)
        key = (target_key, a.shape, a.dtype.str, hashlib.sha256(a.tobytes()).digest(),
               float(bandwidth_factor), bool(reflect))
        if key not in self.fits:
            self.fits[key] = GaussianKDE(target(prior), bandwidth_factor, reflect)
            self.fit_count += 1
        return self.fits[key]


def posterior_bank(model, design, rng: np.random.Generator, *, n_prior: int, draws: int,
                   warmup: int, chains: int = 4, init_bank: int = 512, outer_y=None,
                   n_outer: int | None = None, method: str = 'mcmc') -> dict:
    """Prior bank, outcomes and posterior draws, all from the stream ``rng``.

    The prior bank (``n_prior`` draws) is taken first. If ``outer_y`` is not
    given, ``n_outer`` outcomes are simulated next from the same stream.
    Returns a dict with ``prior``, ``y``, ``samples`` (outcome, chain, draw,
    parameter) and ``posterior_diagnostics``.
    """
    prior = model.sample_prior(n_prior, rng)
    if outer_y is None:
        if n_outer is None:
            raise ValueError('Give either outer_y or n_outer.')
        truth = model.sample_prior(n_outer, rng)
        y = model.learning_mean(truth, design)+rng.normal(0, model.noise_sd, len(truth))
    else:
        y = np.asarray(outer_y)
    samples, diag = sample_posterior(model, y, design, rng, draws=draws, warmup=warmup,
                                     chains=chains, method=method, init_bank=init_bank)
    return {'prior': prior, 'y': y, 'samples': samples, 'posterior_diagnostics': diag}


def posterior_mc_estimate(bank: dict, target, bandwidth_factor: float = 1., reflect: bool = True,
                          rhat_limit: float = 1.01, ess_minimum: float = 100, *,
                          prior_cache: PriorKDECache | None = None, target_key=None) -> dict:
    """Cross-fitted KDE estimate of the validation EIG from a posterior bank.

    ``target`` maps an array of parameters (n, dim) to the scalar coordinate
    whose density is estimated (Z or sqrt(Z)); ``bandwidth_factor``
    multiplies Scott's factor of every KDE (``gooed.kde.GaussianKDE``).
    Returns the estimate, the per-outcome values and their standard error,
    and the flagged outcomes.
    With ``prior_cache``, supply a hashable ``target_key`` identifying the
    model, reference, and coordinate. Prior draws are still generated in their
    original order, preserving the posterior sampler's random stream.
    """
    started = time.perf_counter()
    if prior_cache is not None and target_key is None:
        raise ValueError('A cached prior KDE requires an explicit target_key.')
    prior_kde = (GaussianKDE(target(bank['prior']), bandwidth_factor, reflect)
                 if prior_cache is None else
                 prior_cache.get(bank['prior'], target, target_key, bandwidth_factor, reflect))
    values = []
    score_diagnostics = []
    unresolved = []
    for i, s in enumerate(bank['samples']):
        z = np.asarray(target(s.reshape(-1, s.shape[-1])))
        if z.ndim == 1:
            z = z[:, None]
        z = z.reshape(s.shape[0], s.shape[1], -1)
        diag = diagnostics(z)
        score_diagnostics.append(diag)
        pd = bank['posterior_diagnostics']['outcomes'][i]
        resolved = (diag['max_rhat'] <= rhat_limit and diag['min_ess_bulk'] >= ess_minimum
                    and pd['max_rhat'] <= rhat_limit and pd['min_ess_bulk'] >= ess_minimum)
        if not resolved:
            unresolved.append(i)
        half = len(z)//2
        a = z[:half].reshape(-1, z.shape[-1])
        b = z[half:].reshape(-1, z.shape[-1])
        fa = GaussianKDE(a, bandwidth_factor, reflect)
        fb = GaussianKDE(b, bandwidth_factor, reflect)
        u = .5*(np.mean(fb.logpdf(a)-prior_kde.logpdf(a))+np.mean(fa.logpdf(b)-prior_kde.logpdf(b)))
        if not np.isfinite(u):
            raise FloatingPointError('Nonfinite cross-fitted value.')
        values.append(float(u))
    v = np.asarray(values)
    return {'estimate': float(v.mean()), 'outcome_values': v.tolist(),
            'outcome_se': float(v.std(ddof=1)/np.sqrt(len(v))) if len(v) > 1 else None,
            'score_diagnostics': score_diagnostics, 'unresolved_outcomes': unresolved,
            'seconds': time.perf_counter()-started}
