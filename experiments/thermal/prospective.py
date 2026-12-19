"""Kernel-mixture estimates of the prospective (Version II) and representative-reference EIGs of the thermal example.

Supports Section 4.4 (prospective validation references: both treatments of
the reference select (50 mm, 357.6 s) in every fitted repetition; the
64-scenario estimates lie within 0.003 nats of the exact values at all nine
candidates) and Figure: thermal Version II, panels (a) and (b); the numbers
are collected by ``summary.py``.

Each repetition draws 64 reference scenarios: a planning parameter from the
prior (a stream independent of the learning simulations), 30 validation
observations N(F(theta_v), 10^2), and the Gaussian reference with their sample
mean and unbiased sample SD. At each of the nine candidates and for each
scenario, and for the representative reference N(F(0.06187, 402250), 10^2),
the kernel conditional density of Y given the KL discrepancy is fitted to
16,384 training pairs and tuned on 1,024 pairs (k in {128, 512, 2048},
extended to 4,096, 8,192 and then the full training bank while the largest
value is selected; alpha in {1e-6, 1e-4, 1e-3, 0.01, 0.05}), and the
kernel-mixture estimate is averaged over 8,192 evaluation pairs, with the
marginal of Y from 4,096 scrambled Sobol prior points. All scenarios share the
learning simulations. The prospective estimate with n scenarios is the mean
over the first n scenarios (n = 8, 16, 32, 64).

Random streams: scenarios
``(seed, 'prospective-thermal', 'planning', 'theta' | 'noise')``; banks
``(seed, 'prospective-thermal', role, 'theta' | 'noise')`` with roles 'train'
(65,536 draws), 'tune' (4,096) and 'eval' (32,768), of which prefixes are
used; Sobol seed ``derived_seed(seed, 'prospective-thermal', 'marginal')``.
Repetition r uses seed 7241983 + 100003 r (r = 0, 1, 2).

Output (results/thermal/prospective/repeat-<r>.json): settings, seed, the scenario
references, and per design: ``representative`` (kernel-mixture estimate for
the representative reference, with SE and quantiles), ``scenario_means``
(64 per-scenario kernel-mixture estimates), ``prefix_means`` (prospective
estimates with 8, 16, 32, 64 scenarios), and the selected k and alpha of every
fit (representative first).

Run from the repository root (one process per repetition, or all in turn):
    python experiments/thermal/prospective.py --repetition 0
    python experiments/thermal/prospective.py              # r = 0, 1, 2
About 8-14 min per repetition on one core (``--quick``: small banks and 8 scenarios, output to work/quick/).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from gooed.io import summary_stats, write_json
from gooed.models import make_model
from gooed.rng import REPETITION_STRIDE

from thermal_setup import (RESULTS, VERSION2, VERSION2_QUICK, designs, output_path, refuse_existing,
                           version2_design_data, version2_kernel_mixture, version2_setup)

SETTINGS = dict(VERSION2, scenario_prefixes=[8, 16, 32, 64])
QUICK = dict(VERSION2_QUICK, scenario_prefixes=[2, 4, 8])


def run(repetition: int, settings: dict, log=print) -> dict:
    model = make_model('thermal')
    seed = settings['seed']+REPETITION_STRIDE*repetition
    setup = version2_setup(model, seed, settings)
    scenarios = setup['planning']['references']
    rows = []
    started = time.perf_counter()
    for di, design in enumerate(designs()):
        tick = time.perf_counter()
        data = version2_design_data(model, setup, design, settings)
        values, fits = [], []
        for reference in [setup['representative'], *scenarios]:
            mixture, fit = version2_kernel_mixture(model, setup, data, reference, settings)
            values.append(mixture)
            fits.append(fit)
        representative, scenario_values = values[0], np.array(values[1:])
        rows.append(dict(
            design_index=di, design=design,
            representative=summary_stats(representative),
            prefix_means={str(n): float(scenario_values[:n].mean()) for n in settings['scenario_prefixes']},
            scenario_means=scenario_values.mean(axis=1),
            selected_k=[f.k for f in fits], selected_alpha=[f.alpha for f in fits],
            seconds=time.perf_counter()-tick))
        log(f'repetition {repetition} design {di}: prospective {rows[-1]["prefix_means"]}, '
            f'representative {rows[-1]["representative"]["mean"]:.4f} ({rows[-1]["seconds"]:.0f} s)', flush=True)
    return dict(repetition=repetition, seed=seed, marginal_seed=setup['marginal_seed'],
                representative_reference=setup['representative'], scenario_references=scenarios,
                settings=settings, rows=rows, seconds=time.perf_counter()-started)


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
    outputs = [output_path(args, RESULTS/'prospective'/f'repeat-{r}.json') for r in args.repetition]
    refuse_existing(outputs, args.overwrite)
    for r, output in zip(args.repetition, outputs):
        result = run(r, settings)
        write_json(output, result, overwrite=args.overwrite)
        print(f'wrote {output} ({result["seconds"]:.0f} s)')


if __name__ == '__main__':
    main()
