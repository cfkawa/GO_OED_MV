"""One repetition of the estimator comparison behind the estimator-accuracy table
(Section 4.5), the budget table of the appendix, and the ten-parameter example
(Section 4.5 and its appendix).

For every candidate design and budget level (small, medium, large; appendix
table of budgets) the script computes the validation-EIG estimates of

* the likelihood kernel and the kernel mixture, with the number of neighbors k
  tuned over {32, ..., 512} and the mixture weight over {1e-6, ..., 0.05};
* the BA estimator;
* the posterior Monte Carlo estimator with KDEs of Z and of sqrt(Z) (small and
  medium budgets only);
* at the medium budget, the same KDE estimator applied to independent
  posterior draws for the same learning outcomes: the exact Gaussian posterior
  at angle indices 0, 4 and 8 of the mean-and-variance example, and prior
  rejection sampling at designs 0 and 9 of the ten-parameter example;
* in the ten-parameter example at the large budget, the kernel and kernel
  mixture retuned with the wider neighbor grid k in {128, ..., 8192} on the
  same training, tuning and evaluation pairs. If 8,192 is selected, 16,384 and
  32,768 are tried as well (the appendix check that the two fits selecting
  8,192 stay there). Paired differences with the k <= 512 kernel and with BA
  on the same evaluation pairs are stored.

The cells are computed by ``gooed.study.forward_estimates`` and
``gooed.study.posterior_estimates``; all draws come from named streams of the
repetition seed, shared by all designs (common random numbers). The paper used
one process per repetition with the seeds

    mean_variance, ten_dimensional: 3518279, 3618282, 3718285
    thermal:                        4518279, 4618282, 4718285

(base seed + 100003 r for repetition r = 0, 1, 2), e.g.

    python experiments/estimator_accuracy/run_study.py --model mean_variance --repetition 0
    python experiments/estimator_accuracy/run_study.py --model thermal --repetition 1
    python experiments/estimator_accuracy/run_study.py --model ten_dimensional --repetition 2

Results go to results/estimator_accuracy/<model>/repeat-<r>.json
(ten-parameter: results/ten_parameter/repeat-<r>.json); ``--quick`` runs tiny
budgets into work/quick/, and runs with another base seed (``--seed``) or a
subset of the cells go to work/partial/. Each file holds the settings
(``model``, ``seed``, ``designs``, ``levels`` with the budgets,
``control_indices``, ...) and ``rows``, one per (design, level), with

  design_index, design, level, seconds;
  forward: kernel, kernel_mixture, ba -> {estimate: {mean, se, n, minimum,
           maximum, quantiles}, selected_k / selected_alpha and tuning scores,
           BA training record}, marginal_seed, model_evaluations {learning,
           validation}, actual_model_evaluations (executed calls), seconds;
  posterior (small, medium): mcmc and, for the controls, independent ->
           {sampler: {model_evaluations, max_rhat, min_ess_bulk, seconds},
           raw, sqrt: {estimate, outcome_se, outcome_values,
           unresolved_outcomes (flagged), score_max_rhat, score_min_ess_bulk,
           validation_evaluations, actual_validation_evaluations}};
  wide (ten-parameter, large): kernel, kernel_mixture (as above) and paired
           {kernel_change, kernel_mixture_change, initial_kernel_minus_ba,
           kernel_minus_ba, kernel_mixture_minus_ba} (summary statistics of
           per-pair differences on the evaluation pairs).

The validation-EIG estimate of a cell is ``forward.<estimator>.estimate.mean``
or ``posterior.mcmc.<raw|sqrt>.estimate``. Runtime per repetition on one core:
19-21 min (mean-and-variance), about 20 min (thermal) and 22-23 min
(ten-parameter); ``--quick`` takes a few seconds.

One cache per budget shares validation outputs and prior KDEs across designs.
The count fields ``model_evaluations`` (forward) and ``validation_evaluations``
(posterior) give the standalone counts, as if nothing were reused;
``actual_model_evaluations`` and ``actual_validation_evaluations`` give the
calls executed in that cell. ``shared_banks`` records the cumulative
validation calls and prior-KDE fits at each budget.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from gooed.estimators.likelihood_kernel import TEN_PARAMETER_K_GRID, ForwardMarginal, tune_kernel
from gooed.estimators.posterior_mc import PriorKDECache
from gooed.io import load_designs, summary_stats, write_json
from gooed.models import make_model
from gooed.rng import REPETITION_STRIDE, derived_seed
from gooed.simulation import ForwardPoolCache, forward_pool, sobol_prior_bank
from gooed.study import CONTROL_LEVEL, POSTERIOR_LEVELS, forward_estimates, level_settings, posterior_estimates

ROOT = Path(__file__).resolve().parents[2]
MODELS = ('mean_variance', 'thermal', 'ten_dimensional')
BASE_SEEDS = {'mean_variance': 3518279, 'thermal': 4518279, 'ten_dimensional': 3518279}
DESIGN_FILES = {'thermal': 'data/thermal_candidates.json',
                'ten_dimensional': 'data/ten_parameter_candidates.json'}
# Designs with the independent-draw control at the medium budget (the paper
# reports it for these two examples only).
CONTROL_INDICES = {'mean_variance': (0, 4, 8), 'thermal': (), 'ten_dimensional': (0, 9)}
# Prior rejection in the ten-parameter example needs up to about 2.3e6
# proposals for one outcome (repetition 1, design 9); the cap is 4e6 per
# outcome. With the library default of 2e6 that outcome does not complete; all
# other outcomes need fewer than 1.6e6 proposals, so the cap changes nothing else.
MAX_PROPOSALS = {'ten_dimensional': 4_000_000}
# Wider neighbor grid (ten-parameter example, large budget) and the endpoint check.
WIDE_LEVELS = {'ten_dimensional': ('large',)}
ENDPOINT_EXTENSION = (16384, 32768)
LEVELS = ('small', 'medium', 'large')
# Tiny budgets for a fast check of the whole pipeline (--quick).
QUICK = {'small': dict(n_train=512, n_tune=256, n_eval=512, n_marginal=256, n_prior=512,
                       n_outer=4, draws=32, warmup=64, chains=4, init_bank=128),
         'medium': dict(n_train=1024, n_tune=256, n_eval=512, n_marginal=512, n_prior=512,
                        n_outer=4, draws=32, warmup=64, chains=4, init_bank=128),
         'large': dict(n_train=2048, n_tune=256, n_eval=512, n_marginal=512)}


def default_output(model_name: str, repetition: int, quick: bool) -> Path:
    if model_name == 'ten_dimensional':
        relative = Path('ten_parameter')/f'repeat-{repetition}.json'
    else:
        relative = Path('estimator_accuracy')/model_name/f'repeat-{repetition}.json'
    return ROOT/('work/quick' if quick else 'results')/relative


def wider_neighbor_search(model, design, settings: dict, seed: int, arrays: dict, *, pool_cache=None) -> dict:
    """Kernel and kernel mixture retuned over the wider k grid, on the pools of the main fit.

    The training and tuning pools reuse validation outputs when ``pool_cache``
    is supplied. Learning responses and the Sobol marginal are regenerated from
    the same streams as in ``forward_estimates``; the evaluation pairs, the
    marginal at those pairs and the k <= 512 kernel and BA log densities are
    the main fit's arrays, so all differences are paired.
    """
    started = time.perf_counter()
    train = forward_pool(model, design, settings['n_train'], seed, 'train', cache=pool_cache)
    tune = forward_pool(model, design, settings['n_tune'], seed, 'tune', cache=pool_cache)
    theta = sobol_prior_bank(model, settings['n_marginal'], derived_seed(seed, model.name, 'marginal'))
    marginal = ForwardMarginal(model.learning_mean(theta, design), model.noise_sd)
    fit = tune_kernel(train['z'], train['means'], tune['z'], tune['y'], model.noise_sd,
                      log_marginal_tune=marginal.log_prob(tune['y']), k_grid=TEN_PARAMETER_K_GRID,
                      k_extension=ENDPOINT_EXTENSION)
    values = fit.estimates(arrays['z'], arrays['y'], arrays['log_marginal'])
    summary = fit.summary()
    tried = [t['k'] for t in summary['k_trials']]
    return dict(
        k_grid=list(TEN_PARAMETER_K_GRID), endpoint_extension=list(ENDPOINT_EXTENSION),
        kernel=dict(estimate=summary_stats(values['kernel']), selected_k=summary['selected_k'],
                    k_trials=summary['k_trials'], k_at_grid_end=summary['k_at_grid_end'],
                    endpoint_extension_tried=any(k in tried for k in ENDPOINT_EXTENSION)),
        kernel_mixture=dict(estimate=summary_stats(values['kernel_mixture']),
                            selected_alpha=summary['selected_alpha'], alpha_trials=summary['alpha_trials']),
        paired=dict(
            kernel_change=summary_stats(values['log_q']-arrays['kernel_log_q']),
            kernel_mixture_change=summary_stats(values['mixture_log_q']-arrays['kernel_mixture_log_q']),
            initial_kernel_minus_ba=summary_stats(arrays['kernel_log_q']-arrays['ba_log_q']),
            kernel_minus_ba=summary_stats(values['log_q']-arrays['ba_log_q']),
            kernel_mixture_minus_ba=summary_stats(values['mixture_log_q']-arrays['ba_log_q'])),
        seconds=time.perf_counter()-started)


def _extreme(values, kind):
    values = np.asarray(values, dtype=float)
    return float(values.max() if kind == 'max' else values.min())


def compact_posterior(out: dict) -> dict:
    """Keep estimates, per-outcome values and flags; reduce per-outcome diagnostics to extremes."""
    result = dict(seconds=out['seconds'])
    for sampler in ('mcmc', 'independent'):
        if sampler not in out:
            continue
        s = out[sampler]['sampler']
        entry = dict(sampler=dict(seconds=s['seconds'], model_evaluations=s['model_evaluations'],
                                  max_rhat=_extreme(s['max_rhat'], 'max'),
                                  min_ess_bulk=_extreme(s['min_ess_bulk'], 'min')))
        for coordinate in ('raw', 'sqrt'):
            c = out[sampler][coordinate]
            entry[coordinate] = dict(
                estimate=c['estimate'], outcome_se=c['outcome_se'], outcome_values=c['outcome_values'],
                unresolved_outcomes=c['unresolved_outcomes'],
                score_max_rhat=_extreme(c['score_max_rhat'], 'max'),
                score_min_ess_bulk=_extreme(c['score_min_ess_bulk'], 'min'),
                validation_evaluations=c['validation_evaluations'],
                actual_validation_evaluations=c['actual_validation_evaluations'], seconds=c['seconds'])
        result[sampler] = entry
    if 'independent_failure' in out:
        failure = out['independent_failure']
        result['independent_failure'] = dict(error=failure['error'], seconds=failure['seconds'],
                                             proposals=[r['proposals'] for r in failure['rejection']])
    return result


def run(model_name: str, designs, seed: int, *, levels=LEVELS, indices=None, controls=None,
        output: Path, overwrite: bool = False, quick: bool = False) -> dict:
    model = make_model(model_name)
    designs = np.asarray(designs, dtype=float)
    indices = list(range(len(designs))) if indices is None else list(indices)
    controls = list(CONTROL_INDICES[model_name] if controls is None else controls)
    settings = {}
    for level in levels:
        settings[level] = level_settings(model_name, level)
        if quick:
            settings[level] = dict(QUICK[level])
            if model_name == 'ten_dimensional' and 'warmup' in settings[level]:
                settings[level]['warmup'] *= 2
    max_proposals = MAX_PROPOSALS.get(model_name, 2_000_000)
    wide_levels = WIDE_LEVELS.get(model_name, ())
    result = dict(model=model.config, reference=model.default_reference, metric='kl', seed=seed,
                  designs=designs, indices=indices, levels=settings, posterior_levels=list(POSTERIOR_LEVELS),
                  control_level=CONTROL_LEVEL, control_indices=controls,
                  rejection_max_proposals=max_proposals if model_name != 'mean_variance' else None,
                  wide_levels=list(wide_levels), quick=quick, rows=[], status='running')
    write_json(output, result, overwrite=overwrite)
    started = time.perf_counter()
    pool_caches = {level: ForwardPoolCache(model, seed) for level in levels}
    prior_caches = {level: PriorKDECache() for level in levels if level in POSTERIOR_LEVELS}
    for j in indices:
        for level in levels:
            tick = time.perf_counter()
            wide = level in wide_levels
            forward = forward_estimates(model, designs[j], settings[level], seed, return_arrays=wide,
                                        ba_options=dict(epochs=20) if quick else None,
                                        pool_cache=pool_caches[level])
            row = dict(design_index=j, design=designs[j], level=level, forward=forward)
            if wide:
                row['wide'] = wider_neighbor_search(model, designs[j], settings[level], seed,
                                                    forward.pop('arrays'), pool_cache=pool_caches[level])
            if level in POSTERIOR_LEVELS:
                row['posterior'] = compact_posterior(posterior_estimates(
                    model, designs[j], settings[level], seed,
                    independent_control=level == CONTROL_LEVEL and j in controls,
                    max_proposals=max_proposals, prior_cache=prior_caches[level]))
            row['seconds'] = time.perf_counter()-tick
            result['rows'].append(row)
            result['shared_banks'] = {
                name: dict(validation_evaluations=cache.validation_evaluations,
                           prior_kde_fits=prior_caches[name].fit_count if name in prior_caches else 0)
                for name, cache in pool_caches.items()}
            write_json(output, result, overwrite=True)
            message = (f'{model_name} seed {seed} d{j} {level}: kernel {forward["kernel"]["estimate"]["mean"]:.4f} '
                       f'(k={forward["kernel"]["selected_k"]}) mixture {forward["kernel_mixture"]["estimate"]["mean"]:.4f} '
                       f'BA {forward["ba"]["estimate"]["mean"]:.4f}')
            if wide:
                message += f' | wide kernel {row["wide"]["kernel"]["estimate"]["mean"]:.4f} (k={row["wide"]["kernel"]["selected_k"]})'
            if 'posterior' in row:
                message += (f' | MCMC raw {row["posterior"]["mcmc"]["raw"]["estimate"]:.4f}'
                            f' sqrt {row["posterior"]["mcmc"]["sqrt"]["estimate"]:.4f}')
            print(message + f' [{row["seconds"]:.0f} s]', flush=True)
    result.update(status='completed', seconds=time.perf_counter()-started)
    write_json(output, result, overwrite=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--model', required=True, choices=MODELS)
    parser.add_argument('--repetition', type=int, default=0,
                        help='repetition r; seed = base seed + 100003 r (default 0)')
    parser.add_argument('--seed', type=int, help='base seed override (default: the paper base seed of --model)')
    parser.add_argument('--designs', help='JSON file with a "designs" list (default: the paper candidates)')
    parser.add_argument('--levels', default=','.join(LEVELS), help='comma-separated budget levels')
    parser.add_argument('--indices', help='comma-separated design indices (default: all)')
    parser.add_argument('--control-indices', help='comma-separated designs with the independent-draw '
                        'control at the medium budget (default: the paper choice; empty for none)')
    parser.add_argument('--output', type=Path, help='result file (default under results/, or work/ '
                        'for --quick, another base seed or a subset of designs or levels)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='tiny budgets, for a fast check')
    args = parser.parse_args(argv)

    base_seed = BASE_SEEDS[args.model] if args.seed is None else args.seed
    seed = base_seed+REPETITION_STRIDE*args.repetition
    if args.designs:
        designs = load_designs(args.designs)
    elif args.model == 'mean_variance':
        designs = make_model('mean_variance').candidate_designs(9)
    else:
        designs = load_designs(ROOT/DESIGN_FILES[args.model])
    levels = args.levels.split(',')
    if not set(levels) <= set(LEVELS):
        sys.exit(f'Levels must be among {LEVELS}.')
    indices = None if args.indices is None else [int(i) for i in args.indices.split(',')]
    controls = None if args.control_indices is None else \
        [int(i) for i in args.control_indices.split(',') if i.strip()]
    output = args.output
    if output is None:
        partial = (indices is not None or levels != list(LEVELS) or args.designs or controls is not None
                   or args.seed is not None)
        output = default_output(args.model, args.repetition, args.quick)
        if partial and not args.quick:
            output = ROOT/'work/partial'/output.relative_to(ROOT/'results')
    run(args.model, designs, seed, levels=levels, indices=indices, controls=controls, output=output,
        overwrite=args.overwrite, quick=args.quick)


if __name__ == '__main__':
    main()
