"""Exact area and Kolmogorov EIGs of the mean-and-variance example (Section 4.3).

Monte Carlo integration of I(Z; Y) for the area and Kolmogorov validation
discrepancies at the nine learning angles (``gooed.exact.mean_variance.
binned_eig_monte_carlo``): 2e7 standard-normal prior draws per run, Z cut into
4,000 equal-probability bins, a^T theta histogrammed on 800 bins over [-6, 6]
in each Z bin and convolved with the noise density, and a 1,201-point y grid.
Two runs with NumPy seeds 11 and 12 are averaged. The KL discrepancy is
computed the same way as a control against the coarea quadrature of
``exact_kl.py``.

Supports the dashed area and Kolmogorov curves of Figure "mean-and-variance
objectives" and the values quoted in Section 4.3 (0.576 and 0.535 at xi = 0,
about 0.14 and 0.12 near pi/2), and the appendix statement that the KL control
reproduces the quadrature within 3e-4 nats.

Output (default ``results/mean_variance/exact_area_ks.json``):
  designs      the nine angles (radians);
  information  {"kl", "area", "ks"}: seed-averaged EIG per angle;
  seed_runs    {"kl", "area", "ks"}: per-seed values (one list per seed);
  checks       largest difference between the two seeds per discrepancy, and
               of the KL control from the coarea values in exact_kl.json;
  settings     Monte Carlo settings.

Run from the repository root (after exact_kl.py, which the KL control reads):
    python experiments/mean_variance/exact_area_ks.py [--quick] [--output FILE] [--overwrite]
About 1 min per seed on one core, with about 2 GB of memory.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from gooed.exact import mean_variance as mv
from gooed.io import read_json, write_json

from mean_variance_setup import output_path

PAPER = dict(n=20_000_000, n_bins=4000, n_u=800, u_bound=6., n_y=1201)
QUICK = dict(n=400_000, n_bins=200, n_u=100, u_bound=6., n_y=1201)
SEEDS = (11, 12)
METRICS = ('kl', 'area', 'ks')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    parser.add_argument('--kl-reference', help='coarea KL values (default results/mean_variance/exact_kl.json)')
    parser.add_argument('--output', help='result file (default results/mean_variance/exact_area_ks.json)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='4e5 draws, output under work/quick/')
    args = parser.parse_args()
    output = output_path(args.output, 'exact_area_ks.json', args.quick)
    settings = QUICK if args.quick else PAPER

    runs = {metric: [] for metric in METRICS}
    seconds = []
    for seed in args.seeds:
        started = time.perf_counter()
        values = mv.binned_eig_monte_carlo(mv.ANGLES, METRICS, seed=seed, **settings)
        seconds.append(time.perf_counter()-started)
        for metric in METRICS:
            runs[metric].append(values[metric])
            print(f'seed {seed} {metric}:', np.round(values[metric], 4), flush=True)
    # The reported EIG is the plain average of the independent runs.
    information = {metric: np.mean(runs[metric], axis=0) for metric in METRICS}
    checks = dict(max_seed_difference={metric: float(np.max(np.ptp(runs[metric], axis=0))) for metric in METRICS})
    kl_path = output_path(args.kl_reference, 'exact_kl.json', args.quick)
    if kl_path.exists():
        coarea = np.asarray(read_json(kl_path)['information']['kl'])
        checks['kl_control_max_abs_difference'] = float(np.max(np.abs(information['kl']-coarea)))
    for metric in METRICS:
        print(f'{metric}: {np.round(information[metric], 4)}  seed difference {checks["max_seed_difference"][metric]:.1e}')
    if 'kl_control_max_abs_difference' in checks:
        print(f'KL control vs coarea quadrature: {checks["kl_control_max_abs_difference"]:.2e}')

    result = dict(
        description='Exact EIGs of the area and Kolmogorov validation discrepancies (KL as a control), '
                    'mean-and-variance example, by binned Monte Carlo integration averaged over seeds.',
        designs=mv.ANGLES, information=information, seed_runs=runs, checks=checks,
        settings=dict(model='mean_variance', prior='N(0, I)', noise_sd=mv.NOISE_SD, reference=[0., 1.],
                      seeds=args.seeds, generator='numpy.random.default_rng(seed).standard_normal',
                      quick=args.quick, **settings),
        seconds=seconds)
    write_json(output, result, overwrite=args.overwrite)
    print('wrote', output)


if __name__ == '__main__':
    main()
