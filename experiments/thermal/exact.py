"""Exact Version I EIGs of the thermal example for the initial and shifted references.

Supports Section 4.4 (fixed reference: parameter optimum 1.277 / 0.069 nats,
validation optimum 1.158 / 0.312 nats, the low-EIG design 0.042 nats, the
exact gains 0.2425, 0.2777, 0.3232 nats of the validation optimum over the
parameter optimum for reference shifts of 0, 20 and 50 degC), Figure:
thermal mechanism (panel a), the exact values of the estimator-accuracy table
(thermal rows), and the shifted-reference comparison of the appendix.

For each reference mean F(0.05, 400000) + shift (shift 0, 20, 50 degC; SD 10)
and each of the nine candidates of data/thermal_candidates.json, the
parameter, predictive and validation EIGs are computed by the quadrature of
``gooed.exact.thermal`` (paper grids).

Output (results/thermal/exact.json):
  designs                list of the nine (L, t)
  information            initial reference (shift 0): {parameter, predictive,
                         validation} -> list over designs (nats)
  shifts                 {"0", "20", "50"} -> {reference_mean, information (as
                         above), argmax {parameter, predictive, validation}
                         (design indices), validation_gain_over_parameter_optimum}
  settings               reference parameter and SD, quadrature grids

Run from the repository root:
    python experiments/thermal/exact.py
About 20 s on one core (``--quick``: coarse grids, a few seconds, written to work/quick/).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from gooed.exact import thermal as tx
from gooed.io import write_json

from thermal_setup import RESULTS, designs, output_path, refuse_existing

SHIFTS = (0.0, 20.0, 50.0)
QUANTITIES = ('parameter', 'predictive', 'validation')
GRID = dict(nk=400, nf=1701, span=7.0, r_lo=-500.0, r_hi=1200.0)
QUICK_GRID = dict(nk=100, nf=426, span=7.0, r_lo=-500.0, r_hi=1200.0)


def compute(candidates, grid_settings, dy=tx.Y_STEP, log=print) -> dict:
    shifts = {}
    for shift in SHIFTS:
        mu = tx.reference_mean(shift)
        grid = tx.kf_grid(mu, **grid_settings)
        rows = [tx.eigs(mu, tuple(d), grid, dy=dy) for d in candidates]
        information = {q: [row[q] for row in rows] for q in QUANTITIES}
        argmax = {q: int(np.argmax(information[q])) for q in QUANTITIES}
        gain = information['validation'][argmax['validation']]-information['validation'][argmax['parameter']]
        shifts[f'{shift:.0f}'] = dict(reference_mean=mu, information=information, argmax=argmax,
                                      validation_gain_over_parameter_optimum=gain)
        log(f'shift {shift:3.0f} degC: reference mean {mu:.4f}; argmax {argmax}; gain {gain:.5f}')
        for d, row in zip(candidates, rows):
            log(f'   {d.tolist()}: ' + '  '.join(f'{q}={row[q]:.5f}' for q in QUANTITIES))
    return shifts


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--output', help='result file (default results/thermal/exact.json)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='coarse grids; output to work/quick/')
    args = parser.parse_args()
    output = output_path(args, RESULTS/'exact.json')
    refuse_existing([output], args.overwrite)
    started = time.perf_counter()
    candidates = designs()
    grid_settings = QUICK_GRID if args.quick else GRID
    dy = 1.0 if args.quick else tx.Y_STEP
    shifts = compute(candidates, grid_settings, dy)
    result = dict(
        designs=candidates, information=shifts['0']['information'], shifts=shifts,
        settings=dict(model='thermal', reference_parameter=tx.REFERENCE_PARAMETER, reference_sd=tx.REFERENCE_SD,
                      reference_mean_shifts=SHIFTS, discrepancy='kl', quick=args.quick,
                      quadrature=dict(grid_settings, c_table_points=6000, y_range=[tx.Y_LOWER, tx.Y_UPPER],
                                      y_step=dy, noise_kernel_half_width=tx.KERNEL_HALF_WIDTH)),
        seconds=time.perf_counter()-started)
    write_json(output, result, overwrite=args.overwrite)
    print(f'wrote {output} ({result["seconds"]:.1f} s)')


if __name__ == '__main__':
    main()
