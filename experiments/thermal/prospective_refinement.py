"""Training refinement of the prospective (Version II) kernel-mixture estimates of the thermal example.

Supports the appendix "Prospective validation settings and checks" (at the
validation optimum, increasing the training pairs from 4,096 to 65,536 moves
the estimate from 0.354 to 0.366 nats without changing the ordering of the
three designs) and Figure: thermal Version II, panel (c); the numbers are
collected by ``summary.py``.

At the parameter optimum, the nominal design and the validation optimum, the
kernel mixture of ``prospective.py`` is refitted for each of the 64 reference
scenarios with 4,096 and with 65,536 training pairs (prefixes of the same
training bank). The scenarios, tuning pairs (1,024), evaluation pairs (8,192),
Sobol marginal and tuning rule are those of ``prospective.py``, regenerated
from the same seed, so the 16,384-pair values are the 64-scenario estimates
of that script.

Output (results/thermal/prospective_refinement/repeat-<r>.json): per focal design
and training count, the prospective estimate (``mean`` over the 64 scenarios
and 8,192 evaluation pairs), the per-scenario estimates and the selected k and
alpha of every fit.

Run from the repository root (one process per repetition, or all in turn):
    python experiments/thermal/prospective_refinement.py --repetition 0
    python experiments/thermal/prospective_refinement.py              # r = 0, 1, 2
About 7-11 min per repetition on one core (``--quick``: small banks, output to work/quick/).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from gooed.io import write_json
from gooed.models import make_model
from gooed.rng import REPETITION_STRIDE

from thermal_setup import (FOCAL_INDICES, RESULTS, VERSION2, VERSION2_QUICK, designs, output_path, refuse_existing,
                           version2_design_data, version2_kernel_mixture, version2_setup)

SETTINGS = dict(VERSION2, focal_indices=list(FOCAL_INDICES), training_counts=[4096, 65536])
QUICK = dict(VERSION2_QUICK, training_counts=[1024, 8192])


def run(repetition: int, settings: dict, log=print) -> dict:
    model = make_model('thermal')
    seed = settings['seed']+REPETITION_STRIDE*repetition
    setup = version2_setup(model, seed, settings)
    candidates = designs()
    rows = []
    started = time.perf_counter()
    for di in settings['focal_indices']:
        tick = time.perf_counter()
        training = {}
        for n in settings['training_counts']:
            data = version2_design_data(model, setup, candidates[di], settings, n_train=n)
            values, fits = [], []
            for reference in setup['planning']['references']:
                mixture, fit = version2_kernel_mixture(model, setup, data, reference, settings)
                values.append(mixture)
                fits.append(fit)
            values = np.array(values)
            training[str(n)] = dict(mean=float(values.mean()), scenario_means=values.mean(axis=1),
                                    selected_k=[f.k for f in fits], selected_alpha=[f.alpha for f in fits])
        rows.append(dict(design_index=di, design=candidates[di], training=training, seconds=time.perf_counter()-tick))
        log(f'repetition {repetition} design {di}: '
            + ' '.join(f'n={n}: {t["mean"]:.4f}' for n, t in training.items())
            + f' ({rows[-1]["seconds"]:.0f} s)', flush=True)
    return dict(repetition=repetition, seed=seed, marginal_seed=setup['marginal_seed'], settings=settings,
                rows=rows, seconds=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--repetition', type=int, nargs='+', default=[0, 1, 2],
                        help='repetition(s) r; seed = base seed + 100003 r (default: 0 1 2)')
    parser.add_argument('--seed', type=int, default=SETTINGS['seed'], help='base seed (repetition r adds 100003 r)')
    parser.add_argument('--output', help='result file (only with a single repetition)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='small banks; output to work/quick/')
    args = parser.parse_args()
    if args.output and len(args.repetition) != 1:
        parser.error('--output needs a single repetition')
    settings = dict(SETTINGS, seed=args.seed, **(QUICK if args.quick else {}), quick=args.quick)
    outputs = [output_path(args, RESULTS/'prospective_refinement'/f'repeat-{r}.json') for r in args.repetition]
    refuse_existing(outputs, args.overwrite)
    for r, output in zip(args.repetition, outputs):
        result = run(r, settings)
        write_json(output, result, overwrite=args.overwrite)
        print(f'wrote {output} ({result["seconds"]:.0f} s)')


if __name__ == '__main__':
    main()
