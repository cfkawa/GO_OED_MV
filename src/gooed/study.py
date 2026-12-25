"""Cell-level estimators of the estimator comparison: the estimator-accuracy
table (Section 4.5), the budget table of the appendix, and the ten-parameter
example (Section 4.5).

One cell is one (design, budget level) of one repetition. ``forward_estimates``
computes the validation-EIG estimates of

* the likelihood kernel and the kernel mixture,
* the BA estimator,

and ``posterior_estimates`` those of the posterior Monte Carlo estimator with
KDEs of Z and of sqrt(Z) (small and medium budgets only) and, optionally, of the
same KDE estimator applied to independent posterior draws (exact Gaussian
posterior for the mean-and-variance example, prior rejection sampling
otherwise). ``LEVELS`` and ``level_settings`` hold the budgets of the appendix
table.

All random quantities come from named streams of the repetition seed
(base seed + 100003 r, ``gooed.rng.REPETITION_STRIDE``), so cells can be
computed in any order and the pools are shared by all designs (common random
numbers). The BA network seed is the repetition seed itself, for every design
and level.

The loop over designs and levels, the paper's control designs and the output
files are in the driver ``experiments/estimator_accuracy/run_study.py``. On
one core a cell takes 3-10 s at the small budget, 45-160 s at the medium
budget (mostly the KDEs of the posterior estimator) and 20-100 s at the large
budget (mostly the BA fit).
"""
from __future__ import annotations

import time
import json

import numpy as np

from .discrepancies import discrepancy
from .estimators.likelihood_kernel import ALPHA_GRID, STUDY_K_GRID, ForwardMarginal, tune_kernel
from .estimators.posterior_mc import PriorKDECache, posterior_bank, posterior_mc_estimate
from .estimators.variational import BA_OPTIONS, fit_ba
from .io import summary_stats, to_jsonable
from .mcmc import RejectionBudgetExceeded, sample_posterior, sample_prior_rejection
from .models import CountedModel
from .rng import derived_seed, named_rng
from .simulation import ForwardPoolCache, forward_pool, sobol_prior_bank

# Budgets of the estimator-accuracy study (appendix budget table). Forward
# estimators: training, tuning and evaluation pairs and Sobol marginal points.
# Posterior estimator (small and medium only): prior bank for the prior KDE,
# outcomes, draws per chain, warmup, chains, and the prior bank used to start
# each chain.
LEVELS = {
    'small': dict(n_train=4096, n_tune=4096, n_eval=16384, n_marginal=1024,
                  n_prior=4096, n_outer=32, draws=128, warmup=512, chains=4, init_bank=512),
    'medium': dict(n_train=16384, n_tune=4096, n_eval=16384, n_marginal=4096,
                   n_prior=16384, n_outer=64, draws=512, warmup=2048, chains=4, init_bank=512),
    'large': dict(n_train=65536, n_tune=4096, n_eval=16384, n_marginal=16384),
}
POSTERIOR_LEVELS = ('small', 'medium')
CONTROL_LEVEL = 'medium'


def level_settings(model_name: str, level: str) -> dict:
    """Budget settings of one level; the ten-parameter example doubles the warmup."""
    settings = dict(LEVELS[level])
    if model_name == 'ten_dimensional' and 'warmup' in settings:
        settings['warmup'] *= 2
    return settings


def forward_estimates(model, design, settings: dict, seed: int, *, k_grid=STUDY_K_GRID,
                      alpha_grid=ALPHA_GRID, k_extension=(), extend_to_bank: bool = False,
                      ba: bool = True, ba_options: dict | None = None,
                      return_arrays: bool = False, pool_cache: ForwardPoolCache | None = None) -> dict:
    """Kernel, kernel-mixture and BA estimates for one design.

    Pools: ``forward_pool`` with roles 'train', 'tune', 'evaluation'. Marginal:
    Sobol prior points with seed ``derived_seed(seed, model.name, 'marginal')``,
    shared by tuning (alpha) and evaluation. The BA seed is ``seed``;
    ``ba_options`` override single entries of ``BA_OPTIONS``. With
    ``return_arrays`` the per-pair evaluation arrays are returned under 'arrays'.
    Pass the same ``pool_cache`` at all designs to reuse validation outputs.
    ``model_evaluations`` gives standalone bank sizes; ``actual_model_evaluations``
    counts evaluations executed by this call, excluding cache hits.
    """
    started = time.perf_counter()
    pool_cache = ForwardPoolCache(model, seed) if pool_cache is None else pool_cache
    validation_before = pool_cache.validation_evaluations
    train = forward_pool(model, design, settings['n_train'], seed, 'train', cache=pool_cache)
    tune = forward_pool(model, design, settings['n_tune'], seed, 'tune', cache=pool_cache)
    evaluation = forward_pool(model, design, settings['n_eval'], seed, 'evaluation', cache=pool_cache)
    marginal_seed = derived_seed(seed, model.name, 'marginal')
    theta_marginal = sobol_prior_bank(model, settings['n_marginal'], marginal_seed)
    marginal = ForwardMarginal(model.learning_mean(theta_marginal, design), model.noise_sd)
    log_r = marginal.log_prob(evaluation['y'])
    log_r_tune = marginal.log_prob(tune['y'])
    out = dict(marginal_seed=marginal_seed, n_marginal=settings['n_marginal'],
               model_evaluations=dict(
                   learning=settings['n_train']+settings['n_tune']+settings['n_eval']+settings['n_marginal'],
                   validation=settings['n_train']+settings['n_tune']+settings['n_eval']),
               seconds=dict(pools=time.perf_counter()-started))
    out['actual_model_evaluations'] = dict(
        learning=out['model_evaluations']['learning'],
        validation=pool_cache.validation_evaluations-validation_before)
    arrays = dict(z=evaluation['z'], y=evaluation['y'], log_marginal=log_r)

    tick = time.perf_counter()
    fit = tune_kernel(train['z'], train['means'], tune['z'], tune['y'], model.noise_sd,
                      log_marginal_tune=log_r_tune, k_grid=k_grid, alpha_grid=alpha_grid,
                      k_extension=k_extension, extend_to_bank=extend_to_bank)
    values = fit.estimates(evaluation['z'], evaluation['y'], log_r)
    summary = fit.summary()
    out['kernel'] = dict(estimate=summary_stats(values['kernel']), selected_k=summary['selected_k'],
                         k_trials=summary['k_trials'], k_at_grid_end=summary['k_at_grid_end'])
    out['kernel_mixture'] = dict(estimate=summary_stats(values['kernel_mixture']),
                                 selected_k=summary['selected_k'], selected_alpha=summary['selected_alpha'],
                                 alpha_trials=summary['alpha_trials'])
    out['seconds']['kernel'] = time.perf_counter()-tick
    arrays.update(kernel_log_q=values['log_q'],
                  kernel_mixture_log_q=values['mixture_log_q'])

    if ba:
        tick = time.perf_counter()
        fitted = fit_ba(train['z'], train['y'], tune['z'], tune['y'], seed=seed,
                        **dict(BA_OPTIONS, **(ba_options or {})))
        log_q = fitted.log_prob(evaluation['z'], evaluation['y'])
        out['ba'] = dict(estimate=summary_stats(log_q-log_r), **fitted.summary())
        out['seconds']['ba'] = time.perf_counter()-tick
        arrays['ba_log_q'] = log_q
    out['seconds']['total'] = time.perf_counter()-started
    if return_arrays:
        out['arrays'] = arrays
    return out


def _sampler_summary(diagnostics: dict, seconds: float, counts: dict) -> dict:
    """Per-outcome convergence diagnostics of the sampled parameters."""
    outcomes = diagnostics['outcomes']
    return dict(seconds=seconds, model_evaluations=counts,
                max_rhat=[d['max_rhat'] for d in outcomes],
                min_ess_bulk=[d['min_ess_bulk'] for d in outcomes])


def posterior_estimates(model, design, settings: dict, seed: int, *, independent_control: bool = False,
                        coordinates=('raw', 'sqrt'), max_proposals: int = 2_000_000,
                        prior_cache: PriorKDECache | None = None) -> dict:
    """Posterior Monte Carlo estimates for one design.

    Outcomes: ``forward_pool`` role 'original-outer'. Prior bank and MCMC:
    stream (seed, model.name, 'mcmc'). Independent-draw control: stream
    (seed, model.name, 'exact'). The KDE coordinates are Z ('raw') and
    sqrt(Z) ('sqrt'), with Scott bandwidth and reflection at zero.
    Model-evaluation counts include the outcome simulation.
    Pass one ``prior_cache`` across designs to reuse the prior KDEs. The
    default cache also shares them with the independent-posterior control.
    """
    started = time.perf_counter()
    prior_cache = PriorKDECache() if prior_cache is None else prior_cache
    counted = CountedModel(model)
    pool = forward_pool(counted, design, settings['n_outer'], seed, 'original-outer')
    tick = time.perf_counter()
    bank = posterior_bank(counted, design, named_rng(seed, model.name, 'mcmc'),
                          n_prior=settings['n_prior'], draws=settings['draws'], warmup=settings['warmup'],
                          chains=settings['chains'], init_bank=settings['init_bank'], outer_y=pool['y'])
    banks = {'mcmc': bank}
    samplers = {'mcmc': _sampler_summary(bank['posterior_diagnostics'], time.perf_counter()-tick,
                                         dict(counted.counts))}
    out = {}
    if independent_control:
        tick = time.perf_counter()
        before = dict(counted.counts)
        rng = named_rng(seed, model.name, 'exact')
        try:
            if model.name == 'mean_variance':
                samples, diag = sample_posterior(counted, bank['y'], design, rng, draws=settings['draws'],
                                                 chains=settings['chains'], method='exact')
            else:
                samples, diag = sample_prior_rejection(counted, bank['y'], design, rng, draws=settings['draws'],
                                                       chains=settings['chains'], max_proposals=max_proposals)
            banks['independent'] = dict(bank, samples=samples, posterior_diagnostics=diag)
            # Charged for the new draws plus the shared outcomes and prior bank.
            shared = dict(prior_draws=settings['n_outer']+settings['n_prior'],
                          learning_evaluations=settings['n_outer'],
                          validation_evaluations=settings['n_outer'], prior_density_evaluations=0)
            counts = {k: counted.counts[k]-before[k]+shared[k] for k in before}
            samplers['independent'] = _sampler_summary(diag, time.perf_counter()-tick, counts)
        except RejectionBudgetExceeded as exc:
            out['independent_failure'] = dict(error=str(exc), seconds=time.perf_counter()-tick,
                                              rejection=exc.metadata['rejection'])
    for sampler, b in banks.items():
        out[sampler] = dict(sampler=samplers[sampler])
        for coordinate in coordinates:
            before = dict(counted.counts)

            def target(theta):
                z = discrepancy(counted, theta, model.default_reference, 'kl')
                return np.sqrt(z) if coordinate == 'sqrt' else z

            target_key = (json.dumps(to_jsonable(model.config), sort_keys=True),
                          tuple(model.default_reference), 'kl', coordinate)
            fits_before = prior_cache.fit_count
            value = posterior_mc_estimate(b, target, bandwidth_factor=1., reflect=True,
                                          prior_cache=prior_cache, target_key=target_key)
            executed = counted.counts['validation_evaluations']-before['validation_evaluations']
            # A reused prior KDE skips the prior-bank evaluations. As for the forward
            # estimators, report the standalone count (prior bank plus posterior draws)
            # and, separately, the evaluations actually executed in this call.
            standalone = executed + (0 if prior_cache.fit_count > fits_before else len(b['prior']))
            out[sampler][coordinate] = dict(
                estimate=value['estimate'], outcome_se=value['outcome_se'],
                outcome_values=value['outcome_values'], unresolved_outcomes=value['unresolved_outcomes'],
                score_max_rhat=[d['max_rhat'] for d in value['score_diagnostics']],
                score_min_ess_bulk=[d['min_ess_bulk'] for d in value['score_diagnostics']],
                validation_evaluations=standalone, actual_validation_evaluations=executed,
                seconds=value['seconds'])
    out['seconds'] = time.perf_counter()-started
    return out
