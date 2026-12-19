"""BA check of the prospective (Version II) kernel-mixture estimates of the thermal example.

Supports the appendix "Prospective validation settings and checks": for four
fixed reference means at the parameter optimum, the nominal design and the
validation optimum, BA estimates exceed the kernel-mixture estimates by
0.0049 nats on average (over 4 references x 3 designs x 3 repetitions); the
average is computed by ``summary.py``.

The four references are the scenarios of ``prospective.py`` whose reference
means are at the 0.1, 0.35, 0.65 and 0.9 quantiles of the 64 scenario means.
For each, the BA conditional density of Y given the KL discrepancy is fitted
to 16,384 training pairs with 4,096 tuning pairs and evaluated on the 8,192
evaluation pairs of ``prospective.py`` with the same Sobol marginal, and the
kernel mixture of ``prospective.py`` is recomputed for the paired difference
(same evaluation pairs).

BA settings of this check: 12 mixture components, two hidden layers of 32 tanh
units, input feature = empirical normal score of Z; Adam with minibatches of
256 and learning rate 1e-3 for 400 epochs without early stopping (the epoch
with the best tuning likelihood is kept). These differ from the main BA
settings of the estimator-accuracy study (minibatches of 512, learning rate
0.002, patience 60) and are kept as they produced the paper's values. The
network seed of each fit is ``derived_seed(seed, 'prospective-thermal', 'ba',
design index, scenario index)``.

Output (results/thermal/prospective_ba/repeat-<r>.json): per focal design and
reference, the BA estimate (mean with SE and quantiles), the paired
kernel-mixture estimate and BA minus kernel mixture, and the BA fit record.

Run from the repository root (one process per repetition, or all in turn):
    python experiments/thermal/prospective_ba.py --repetition 0
    python experiments/thermal/prospective_ba.py              # r = 0, 1, 2
About 9-10 min per repetition on one core (12 fits) (``--quick``: small banks and 20 epochs, output to work/quick/).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from gooed.estimators.variational import fit_ba
from gooed.io import summary_stats, write_json
from gooed.models import make_model
from gooed.rng import REPETITION_STRIDE, derived_seed

from thermal_setup import (FOCAL_INDICES, RESULTS, VERSION2, VERSION2_QUICK, VERSION2_STREAM, designs, kl_targets,
                           learning_data, output_path, refuse_existing, version2_design_data, version2_kernel_mixture,
                           version2_setup)

BA_OPTIONS = dict(components=12, hidden=32, epochs=400, batch_size=256, lr=1e-3, min_std=1e-3,
                  threads=1, patience=None)
SETTINGS = dict(VERSION2, focal_indices=list(FOCAL_INDICES), reference_quantiles=[.1, .35, .65, .9],
                n_train_ba=16384, n_tune_ba=4096, ba_options=BA_OPTIONS)
QUICK = dict(VERSION2_QUICK, n_train_ba=2048, n_tune_ba=1024, ba_options=dict(BA_OPTIONS, epochs=20))


def chosen_scenarios(references, quantiles) -> np.ndarray:
    """Scenario indices whose reference means sit at the given quantile ranks."""
    order = np.argsort(references[:, 0])
    ranks = np.rint(np.array(quantiles)*(len(order)-1)).astype(int)
    return order[ranks]


def run(repetition: int, settings: dict, log=print) -> dict:
    model = make_model('thermal')
    seed = settings['seed']+REPETITION_STRIDE*repetition
    setup = version2_setup(model, seed, settings)
    references = setup['planning']['references']
    chosen = chosen_scenarios(references, settings['reference_quantiles'])
    banks = setup['banks']
    candidates = designs()
    rows = []
    started = time.perf_counter()
    for di in settings['focal_indices']:
        data = version2_design_data(model, setup, candidates[di], settings)
        train_y = learning_data(model, banks['train'], candidates[di], settings['n_train_ba'])[1]
        tune_y = learning_data(model, banks['tune'], candidates[di], settings['n_tune_ba'])[1]
        for ri in chosen:
            tick = time.perf_counter()
            reference = references[ri]
            fit_seed = derived_seed(seed, VERSION2_STREAM, 'ba', int(di), int(ri))
            fit = fit_ba(kl_targets(banks['train'], reference, settings['n_train_ba']), train_y,
                         kl_targets(banks['tune'], reference, settings['n_tune_ba']), tune_y,
                         seed=fit_seed, **settings['ba_options'])
            ba = fit.log_prob(kl_targets(banks['eval'], reference, settings['n_eval']), data['eval_y'])-data['log_r']
            mixture, _ = version2_kernel_mixture(model, setup, data, reference, settings)
            rows.append(dict(design_index=di, scenario_index=int(ri), reference=reference,
                             ba=summary_stats(ba), kernel_mixture=float(mixture.mean()),
                             ba_minus_kernel_mixture=summary_stats(ba-mixture), fit=fit.summary(),
                             seconds=time.perf_counter()-tick))
            log(f'repetition {repetition} design {di} scenario {ri}: BA {rows[-1]["ba"]["mean"]:.4f}, '
                f'BA - kernel mixture {rows[-1]["ba_minus_kernel_mixture"]["mean"]:+.4f} '
                f'({rows[-1]["seconds"]:.0f} s)', flush=True)
    return dict(repetition=repetition, seed=seed, marginal_seed=setup['marginal_seed'],
                scenario_indices=chosen, settings=settings, rows=rows, seconds=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--repetition', type=int, nargs='+', default=[0, 1, 2],
                        help='repetition(s) r; seed = base seed + 100003 r (default: 0 1 2)')
    parser.add_argument('--seed', type=int, default=SETTINGS['seed'], help='base seed (repetition r adds 100003 r)')
    parser.add_argument('--output', help='result file (only with a single repetition)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='small banks and few epochs; output to work/quick/')
    args = parser.parse_args()
    if args.output and len(args.repetition) != 1:
        parser.error('--output needs a single repetition')
    settings = dict(SETTINGS, seed=args.seed, **(QUICK if args.quick else {}), quick=args.quick)
    outputs = [output_path(args, RESULTS/'prospective_ba'/f'repeat-{r}.json') for r in args.repetition]
    refuse_existing(outputs, args.overwrite)
    for r, output in zip(args.repetition, outputs):
        result = run(r, settings)
        write_json(output, result, overwrite=args.overwrite)
        print(f'wrote {output} ({result["seconds"]:.0f} s)')


if __name__ == '__main__':
    main()
