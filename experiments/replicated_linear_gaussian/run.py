"""Replicated linear-Gaussian example: kernel, kernel-mixture and BA estimates for one job.

Supports the paragraph "Vector learning observations" of Section 4.5 and the
appendix section on replicated learning observations. One job is one
repetition, one number of replicates m and one input (the vector Y in R^m or
its mean). At each of the nine angles and for the signed and KL
discrepancies it computes

* the likelihood-kernel estimate (k tuned on {32, ..., 2048}) and the kernel
  mixture (alpha tuned on {1e-6, 1e-4, 1e-3, 0.01, 0.05}); for the vector
  input the kernel conditional and the marginal use the product of the
  replicate likelihoods;
* the BA estimate (paper settings; for the vector input the mixture
  components have diagonal covariance in R^m);
* the exact EIG and diagnostics with the exact densities: the mean
  conditional KL gap of each estimator and the error of the Sobol marginal.

The marginal r is a mixture over 16,384 scrambled Sobol prior points for all
estimators. The paper ran the mean input for m = 4, 16, 64; at m = 1 the two
inputs coincide and the vector job serves for both.

Usage (from the repository root):

    python experiments/replicated_linear_gaussian/run.py --repetition 0 --m 4 --input vector

writes results/replicated_linear_gaussian/estimators/r0-m4-vector.json. The
paper's 21 jobs are repetitions 0-2 with (m, input) in {(1, vector), (4, vector),
(4, mean), (16, vector), (16, mean), (64, vector), (64, mean)}. Runtime per
job on one core: 8-9 min (m = 4) and 17-21 min (m = 16, 64) for the mean
input; about 9 min, 33-36 min, 85-86 min and 4.0-4.2 h for the vector input
at m = 1, 4, 16, 64 (the diagonal BA fit dominates).
``--quick`` runs tiny budgets into work/quick/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from gooed.estimators.likelihood_kernel import ALPHA_GRID, WIDE_K_GRID, tune_kernel
from gooed.estimators.variational import BA_OPTIONS, fit_ba
from gooed.io import repo_root, summary_stats, write_json
from gooed.models import make_model
from gooed.rng import derived_seed

from replicated_setup import (ANGLES, BUDGET, INPUTS, KL_QUADRATURE_ORDER, MAX_REPLICATES, METRICS, QUICK_BUDGET,
                              SEED, AngleSetup, discrepancy_values, exact_eig, marginal_bank, repetition_seed,
                              seed_input_key, simulate_pools)

RESULTS = Path('results/replicated_linear_gaussian/estimators')


def job_name(rep: int, m: int, input_kind: str) -> str:
    return f'r{rep}-m{m}-{input_kind}.json'


def run_job(rep: int, m: int, input_kind: str, *, budget=BUDGET, ba_options=None, log=print) -> dict:
    model = make_model('linear_gaussian')
    seed = repetition_seed(rep)
    ba_options = dict(BA_OPTIONS if ba_options is None else ba_options)
    pools = simulate_pools(model, seed, budget)
    marginal_theta = marginal_bank(model, seed, budget['n_marginal'])
    result = dict(rep=rep, m=m, input=input_kind, seed=seed,
                  settings=dict(base_seed=SEED, angles=list(ANGLES), metrics=list(METRICS), **budget,
                                k_grid=list(WIDE_K_GRID), alpha_grid=list(ALPHA_GRID), ba=ba_options,
                                kl_quadrature_order=KL_QUADRATURE_ORDER, max_replicates=MAX_REPLICATES),
                  rows=[])
    started = time.perf_counter()
    for angle in ANGLES:
        setup = AngleSetup(model, pools, marginal_theta, angle, m, input_kind)
        y = setup.y
        tick = time.perf_counter()
        log_r = setup.marginal.log_prob(y['eval'])
        log_r_tune = setup.marginal.log_prob(y['tune'])
        marginal_seconds = time.perf_counter()-tick
        log_r_exact = setup.log_marginal_exact
        for metric in METRICS:
            z = {role: discrepancy_values(p['s'], metric) for role, p in pools.items()}
            truth = setup.exact_log_conditional(pools['eval']['s'], metric)
            exact = exact_eig(metric, angle, m, model)
            row = dict(angle=angle, metric=metric, exact=exact,
                       exact_density_mc=summary_stats(truth-log_r_exact),
                       marginal_error=summary_stats(log_r_exact-log_r), marginal_seconds=marginal_seconds)

            tick = time.perf_counter()
            fit = tune_kernel(z['train'], setup.means_train, z['tune'], y['tune'], setup.noise_sd,
                              log_marginal_tune=log_r_tune, k_grid=WIDE_K_GRID)
            values = fit.estimates(z['eval'], y['eval'], log_r)
            log_q, mixed = values['log_q'], values['mixture_log_q']
            row['kernel'] = dict(selected_k=fit.k, k_trials=fit.k_trials,
                                 estimate=summary_stats(log_q-log_r),
                                 estimate_exact_marginal=summary_stats(log_q-log_r_exact),
                                 gap=summary_stats(truth-log_q), seconds=time.perf_counter()-tick)
            row['kernel_mixture'] = dict(selected_alpha=fit.alpha, alpha_trials=fit.alpha_trials,
                                         estimate=summary_stats(mixed-log_r), gap=summary_stats(truth-mixed))

            tick = time.perf_counter()
            # Per-fit network seed; the key types matter (the angle is a float,
            # m an int).
            ba_seed = derived_seed(seed, 'ba', angle, metric, m, seed_input_key(input_kind))
            ba = fit_ba(z['train'], y['train'], z['tune'], y['tune'], seed=ba_seed, **ba_options)
            log_q = ba.log_prob(z['eval'], y['eval'])
            row['ba'] = dict(seed=ba_seed, estimate=summary_stats(log_q-log_r),
                             estimate_exact_marginal=summary_stats(log_q-log_r_exact),
                             gap=summary_stats(truth-log_q), epochs_completed=ba.metadata['epochs_completed'],
                             selected_epoch=ba.metadata['selected_epoch'],
                             tune_mean_log_density=ba.metadata['tune_mean_log_density'],
                             seconds=time.perf_counter()-tick)
            result['rows'].append(row)
            log(f'r{rep} m{m} {input_kind} angle {angle:.3f} {metric}: exact {exact:.4f}  '
                f'kernel {row["kernel"]["estimate"]["mean"]:.4f} (k={fit.k})  '
                f'mixture {row["kernel_mixture"]["estimate"]["mean"]:.4f}  '
                f'BA {row["ba"]["estimate"]["mean"]:.4f}  '
                f'[{row["kernel"]["seconds"]:.0f} s / {row["ba"]["seconds"]:.0f} s]')
    result['seconds'] = time.perf_counter()-started
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--repetition', type=int, required=True, help='repetition r (seed 731905 + 100003 r)')
    parser.add_argument('--m', type=int, required=True, help='number of replicate learning observations')
    parser.add_argument('--input', choices=INPUTS, required=True, help='vector Y in R^m or its mean')
    parser.add_argument('--output', help='result JSON (default: results/replicated_linear_gaussian/estimators/'
                                         'r<r>-m<m>-<input>.json)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='tiny budgets and 10 BA epochs, written to work/quick/')
    args = parser.parse_args(argv)
    if not 1 <= args.m <= MAX_REPLICATES:
        parser.error(f'm must be between 1 and {MAX_REPLICATES}.')
    if args.input == 'mean' and args.m == 1:
        parser.error('At m = 1 the mean input equals the vector input; the paper uses the vector job.')
    root = repo_root()
    if args.quick:
        budget, ba_options = QUICK_BUDGET, dict(BA_OPTIONS, epochs=10)
        default = root/'work/quick/replicated_linear_gaussian/estimators'/job_name(args.repetition, args.m, args.input)
    else:
        budget, ba_options = BUDGET, BA_OPTIONS
        default = root/RESULTS/job_name(args.repetition, args.m, args.input)
    output = Path(args.output) if args.output else default
    if output.exists() and not args.overwrite:
        parser.error(f'{output} exists; pass --overwrite to replace it.')
    result = run_job(args.repetition, args.m, args.input, budget=budget, ba_options=ba_options,
                     log=lambda text: print(text, flush=True))
    write_json(output, result, overwrite=args.overwrite)
    print(f'wrote {output} ({result["seconds"]:.0f} s)')


if __name__ == '__main__':
    sys.exit(main())
