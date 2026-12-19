"""Replicated linear-Gaussian example: BA with full-covariance components on the vector input.

Supports the full-covariance BA RMSEs of Section 4.5 (vector learning
observations). It reuses the pools, Sobol marginal, exact EIGs and BA seeds
of ``run.py``, so the only difference from the diagonal BA of the vector
input is the component covariance (``full_covariance_ba.py``). The paper
fits m in {4, 16, 64}, three repetitions, nine angles and both
discrepancies (162 fits); each fit is written to its own file

    results/replicated_linear_gaussian/full_covariance/r<r>-m<m>-a<angle index>-<metric>.json

Usage (from the repository root; by default all angles and both
discrepancies of one repetition and m, one after the other):

    python experiments/replicated_linear_gaussian/run_full_covariance.py --repetition 0 --m 4
    python experiments/replicated_linear_gaussian/run_full_covariance.py --repetition 0 --m 64 --angle-index 2 --metric kl

Runtime per fit on one core, on average: 42 s at m = 4, 9 min at m = 16 and
1.8 h at m = 64 (108 CPU hours for all 162 fits). ``--quick`` runs tiny
budgets into work/quick/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from gooed.estimators.variational import BA_OPTIONS
from gooed.io import repo_root, summary_stats, write_json
from gooed.models import make_model
from gooed.rng import derived_seed

from replicated_setup import (ANGLES, BUDGET, METRICS, QUICK_BUDGET, SEED, AngleSetup, discrepancy_values,
                              exact_eig, marginal_bank, repetition_seed, simulate_pools)
from full_covariance_ba import fit_full_covariance_ba

RESULTS = Path('results/replicated_linear_gaussian/full_covariance')


def fit_name(rep: int, m: int, angle_index: int, metric: str) -> str:
    return f'r{rep}-m{m}-a{angle_index}-{metric}.json'


def run_fits(rep: int, m: int, angle_indices, metrics, output_dir: Path, *, budget=BUDGET, ba_options=None,
             overwrite: bool = False, log=print):
    model = make_model('linear_gaussian')
    seed = repetition_seed(rep)
    ba_options = dict(BA_OPTIONS if ba_options is None else ba_options)
    existing = [output_dir/fit_name(rep, m, i, metric) for i in angle_indices for metric in metrics
                if (output_dir/fit_name(rep, m, i, metric)).exists()]
    if existing and not overwrite:
        raise FileExistsError(f'{existing[0]} exists; pass --overwrite to replace it.')
    pools = simulate_pools(model, seed, budget)
    marginal_theta = marginal_bank(model, seed, budget['n_marginal'])
    for index in angle_indices:
        angle = ANGLES[index]
        setup = AngleSetup(model, pools, marginal_theta, angle, m, 'vector')
        y = setup.y
        log_r = setup.marginal.log_prob(y['eval'])
        log_r_exact = setup.log_marginal_exact
        for metric in metrics:
            path = output_dir/fit_name(rep, m, index, metric)
            z = {role: discrepancy_values(p['s'], metric) for role, p in pools.items()}
            truth = setup.exact_log_conditional(pools['eval']['s'], metric)
            exact = exact_eig(metric, angle, m, model)
            # Same network seed as the diagonal BA of the vector input.
            ba_seed = derived_seed(seed, 'ba', angle, metric, m, 'vector')
            tick = time.perf_counter()
            fit = fit_full_covariance_ba(z['train'], y['train'], z['tune'], y['tune'], seed=ba_seed, **ba_options)
            log_q = fit.log_prob(z['eval'], y['eval'])
            md = fit.metadata
            result = dict(rep=rep, m=m, angle_index=index, angle=angle, metric=metric, seed=seed,
                          settings=dict(base_seed=SEED, **budget, ba=ba_options, ba_seed=ba_seed,
                                        train_dtype=md['train_dtype']),
                          exact=exact,
                          full_covariance_ba=dict(estimate=summary_stats(log_q-log_r),
                                                  estimate_exact_marginal=summary_stats(log_q-log_r_exact),
                                                  gap=summary_stats(truth-log_q),
                                                  epochs_completed=md['epochs_completed'],
                                                  selected_epoch=md['selected_epoch'],
                                                  best_tune_nll=md['best_tune_nll'],
                                                  seconds=time.perf_counter()-tick))
            write_json(path, result, overwrite=overwrite)
            row = result['full_covariance_ba']
            log(f'r{rep} m{m} angle {angle:.3f} {metric}: exact {exact:.4f}  full-covariance BA '
                f'{row["estimate"]["mean"]:.4f}  gap {row["gap"]["mean"]:.4f}  epochs '
                f'{md["selected_epoch"]}/{md["epochs_completed"]}  [{row["seconds"]:.0f} s]')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--repetition', type=int, required=True, help='repetition r (seed 731905 + 100003 r)')
    parser.add_argument('--m', type=int, required=True, help='number of replicate learning observations')
    parser.add_argument('--angle-index', type=int, action='append',
                        help='index into the nine angles (repeatable; default: all)')
    parser.add_argument('--metric', choices=METRICS, action='append', help='discrepancy (default: both)')
    parser.add_argument('--output-dir', help='folder for the per-fit JSON files '
                                             '(default: results/replicated_linear_gaussian/full_covariance)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='tiny budgets and 10 epochs, written to work/quick/')
    args = parser.parse_args(argv)
    if args.m < 2:
        parser.error('The full-covariance family needs m >= 2.')
    indices = args.angle_index if args.angle_index else list(range(len(ANGLES)))
    if any(not 0 <= i < len(ANGLES) for i in indices):
        parser.error('Angle indices run from 0 to 8.')
    root = repo_root()
    if args.quick:
        budget, ba_options = QUICK_BUDGET, dict(BA_OPTIONS, epochs=10)
        default = root/'work/quick/replicated_linear_gaussian/full_covariance'
    else:
        budget, ba_options = BUDGET, BA_OPTIONS
        default = root/RESULTS
    run_fits(args.repetition, args.m, indices, args.metric or list(METRICS),
             Path(args.output_dir) if args.output_dir else default, budget=budget, ba_options=ba_options,
             overwrite=args.overwrite, log=lambda text: print(text, flush=True))


if __name__ == '__main__':
    sys.exit(main())
