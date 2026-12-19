"""Evaluation-sample refinement of the large-budget fits in the mean-and-variance
example (appendix, mean-and-variance settings and checks: "with the largest
fits held fixed, increasing the evaluation pairs from 16,384 to 131,072 lowers
both RMSEs to at most 0.0032 nats").

For each repetition and angle, the likelihood kernel (k tuned over
{32, ..., 512}) and the BA estimator are fitted exactly as in the large budget
of the estimator comparison (65,536 training and 4,096 tuning pairs, BA seed =
repetition seed; ``run_study.py``), which reproduces those fits, since the fitting is
deterministic. They are then evaluated, unchanged, on the first 16,384, 65,536 and
131,072 pairs of the study's evaluation stream (the first 16,384 are the
study's evaluation pairs) with the exact learning marginal N(0, 1.09) in place
of the Sobol mixture.

Output (results/estimator_accuracy/mean_variance/evaluation_refinement.json):
``settings`` and ``rows`` with one entry per (repetition, design, method):
``repetition, seed, design_index, angle, method ('kernel' or 'ba')``, the
fit summary (``selected_k`` or the BA training record) and ``prefixes``, a
list of {n, mean, se} of log q(y | z) - log r(y) over the first n pairs. The
RMSEs against the exact EIG are computed by ``summarize.py``.

    python experiments/estimator_accuracy/evaluation_refinement.py

Runtime about 20 min on one core (27 BA fits on 65,536 pairs); ``--quick``
uses tiny budgets and writes to work/quick/.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

from gooed.estimators.likelihood_kernel import STUDY_K_GRID, tune_kernel
from gooed.estimators.variational import BA_OPTIONS, fit_ba
from gooed.io import write_json
from gooed.models import make_model
from gooed.rng import REPETITION_STRIDE
from gooed.simulation import ForwardPoolCache, forward_pool
from gooed.study import level_settings

ROOT = Path(__file__).resolve().parents[2]
SEED = 3518279
SIZES = (16384, 65536, 131072)


def run(output: Path, *, repetitions=(0, 1, 2), sizes=SIZES, settings=None, ba_options=None,
        overwrite: bool = False) -> dict:
    model = make_model('mean_variance')
    designs = model.candidate_designs(9)
    settings = settings or level_settings('mean_variance', 'large')
    ba_options = dict(BA_OPTIONS, **(ba_options or {}))
    # The learning observation is cos(xi) theta_1 + sin(xi) theta_2 + noise
    # with a standard normal prior, so its marginal is N(0, 1 + noise_sd^2) at
    # every angle.
    marginal_sd = np.sqrt(1+model.noise_sd**2)
    result = dict(model=model.config, reference=model.default_reference, metric='kl', designs=designs,
                  settings=dict(n_train=settings['n_train'], n_tune=settings['n_tune'], sizes=list(sizes),
                                k_grid=list(STUDY_K_GRID), ba_options=ba_options, marginal='exact',
                                marginal_sd=marginal_sd,
                                seeds=[SEED+REPETITION_STRIDE*r for r in repetitions]),
                  rows=[], status='running')
    write_json(output, result, overwrite=overwrite)
    started = time.perf_counter()
    for r in repetitions:
        seed = SEED+REPETITION_STRIDE*r
        pool_cache = ForwardPoolCache(model, seed)
        for j, design in enumerate(designs):
            tick = time.perf_counter()
            train = forward_pool(model, design, settings['n_train'], seed, 'train', cache=pool_cache)
            tune = forward_pool(model, design, settings['n_tune'], seed, 'tune', cache=pool_cache)
            evaluation = forward_pool(model, design, sizes[-1], seed, 'evaluation', cache=pool_cache)
            log_r = norm.logpdf(evaluation['y'], 0, marginal_sd)
            kernel = tune_kernel(train['z'], train['means'], tune['z'], tune['y'], model.noise_sd)
            ba = fit_ba(train['z'], train['y'], tune['z'], tune['y'], seed=seed, **ba_options)
            common = dict(repetition=r, seed=seed, design_index=j, angle=float(design[0]))
            for method, fit, record in [('kernel', kernel, dict(selected_k=kernel.k)),
                                        ('ba', ba, dict(ba=ba.summary()))]:
                values = fit.log_prob(evaluation['z'], evaluation['y'])-log_r
                prefixes = [dict(n=n, mean=float(values[:n].mean()),
                                 se=float(values[:n].std(ddof=1)/np.sqrt(n))) for n in sizes]
                result['rows'].append(dict(common, method=method, **record, prefixes=prefixes))
            write_json(output, result, overwrite=True)
            print(f'repetition {r} angle {j}: kernel (k={kernel.k}) '
                  + ' '.join(f'{p["mean"]:.4f}' for p in result['rows'][-2]['prefixes'])
                  + ' | BA ' + ' '.join(f'{p["mean"]:.4f}' for p in result['rows'][-1]['prefixes'])
                  + f' [{time.perf_counter()-tick:.0f} s]', flush=True)
    result.update(status='completed', seconds=time.perf_counter()-started)
    write_json(output, result, overwrite=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='tiny budgets, for a fast check')
    args = parser.parse_args(argv)
    relative = Path('estimator_accuracy/mean_variance/evaluation_refinement.json')
    if args.quick:
        output = args.output or ROOT/'work/quick'/relative
        run(output, repetitions=(0,), sizes=(512, 1024, 2048), settings=dict(n_train=2048, n_tune=256),
            ba_options=dict(epochs=20), overwrite=args.overwrite)
    else:
        run(args.output or ROOT/'results'/relative, overwrite=args.overwrite)


if __name__ == '__main__':
    main()
