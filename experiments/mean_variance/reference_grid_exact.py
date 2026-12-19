"""Exact KL objectives for the reference grid of the mean-and-variance example (Section 4.3).

With prior covariance diag(1.21, 1) the parameter and predictive EIGs,
log[1 + (1.21 cos^2 xi + sin^2 xi) / 0.3^2] / 2, have the unique maximizer
xi = 0. For each of the nine Gaussian references (means {0, 1, 2}, SDs
{0.5, 1, 2}) this script computes the KL-discrepancy EIG at the nine angles by
coarea quadrature (``gooed.exact.mean_variance.kl_eig_coarea`` with score 256,
observation 384, level set 96, bound 14), and repeats it at lower orders
(256, 256, 64, bound 12) to report the change. It supports Figure
"reference-grid optima" (KL-EIG maximizer and its gain over xi = 0), the black
curves of Figure "reference-grid estimators" and the numbers quoted with them
(eight of nine references move away from xi = 0, gains 0.047-0.954 nats; the
mean-0 references select 0, pi/4, pi/2; the top-two gap 0.000946 for mean 0,
SD 1).

Output (default ``results/mean_variance/reference_grid_exact.json``):
  designs      the nine angles (radians);
  references   list of {id, mean, sd};
  information  {reference id: KL EIG per angle};
  parameter_eig  parameter (= predictive) EIG per angle;
  optima       per reference: selected index and angle, gain over xi = 0, gap to the runner-up;
  checks       largest change from the lower-order quadrature, quadrature masses;
  settings.

Run from the repository root:
    python experiments/mean_variance/reference_grid_exact.py [--quick] [--no-check] [--output FILE] [--overwrite]
About 3.6 min on one core (2.5 min without the lower-order check).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from gooed.exact.mean_variance import ANGLES, NOISE_SD, kl_eig_coarea
from gooed.io import write_json

from mean_variance_setup import GRID_PRIOR_SD, GRID_REFERENCES, output_path

PAPER = dict(score_order=256, observation_order=384, inner_order=96, bound=14.)
CHECK = dict(score_order=256, observation_order=256, inner_order=64, bound=12.)
QUICK = dict(score_order=48, observation_order=64, inner_order=24, bound=14.)
QUICK_CHECK = dict(score_order=32, observation_order=48, inner_order=16, bound=12.)


def parameter_eig(angle: float) -> float:
    """Parameter (and predictive) EIG log(a^T Sigma a + 0.3^2) / 2 - log(0.3)."""
    a = np.array([np.cos(angle), np.sin(angle)])
    return float(.5*np.log((a@np.diag(GRID_PRIOR_SD**2)@a+NOISE_SD**2)/NOISE_SD**2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--no-check', action='store_true', help='skip the lower-order quadrature')
    parser.add_argument('--output', help='result file (default results/mean_variance/reference_grid_exact.json)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='low orders, output under work/quick/')
    args = parser.parse_args()
    output = output_path(args.output, 'reference_grid_exact.json', args.quick)
    settings, check = (QUICK, QUICK_CHECK) if args.quick else (PAPER, CHECK)

    information, optima, changes, masses, seconds = {}, {}, {}, {}, {}
    for ref in GRID_REFERENCES:
        started = time.perf_counter()
        result = kl_eig_coarea(ANGLES, ref_mean=ref['mean'], ref_sd=ref['sd'], prior_sd=GRID_PRIOR_SD,
                               noise_sd=NOISE_SD, **settings)
        seconds[ref['id']] = time.perf_counter()-started
        curve = result['information']
        information[ref['id']] = curve
        masses[ref['id']] = dict(score=result['score_mass'], joint=result['joint_mass'])
        best = int(np.argmax(curve))
        ordered = np.sort(curve)
        optima[ref['id']] = dict(selected_index=best, selected_angle=float(ANGLES[best]),
                                 gain_over_zero=float(curve[best]-curve[0]),
                                 runner_up_gap=float(ordered[-1]-ordered[-2]))
        if not args.no_check:
            coarse = kl_eig_coarea(ANGLES, ref_mean=ref['mean'], ref_sd=ref['sd'], prior_sd=GRID_PRIOR_SD,
                                   noise_sd=NOISE_SD, **check)['information']
            changes[ref['id']] = float(np.max(np.abs(curve-coarse)))
        print(f'{ref["id"]:9s} EIG {np.round(curve, 4)} -> index {best}, gain {curve[best]-curve[0]:.5f}'
              f' ({seconds[ref["id"]]:.1f} s)', flush=True)
    gains = [o['gain_over_zero'] for o in optima.values() if o['selected_index'] != 0]
    moved = sum(o['selected_index'] != 0 for o in optima.values())
    print(f'{moved} of {len(optima)} references move away from xi = 0; gains {min(gains):.4f} to {max(gains):.4f}')
    checks = dict(score_mass=masses)
    if changes:
        checks.update(lower_order=check, max_change_from_lower_order=max(changes.values()),
                      change_from_lower_order=changes)
        print(f'largest change from the lower-order quadrature: {max(changes.values()):.2g}')
    out = dict(description='Exact KL-discrepancy EIGs for the nine references of the mean-and-variance '
                           'reference grid, by coarea quadrature.',
               designs=ANGLES, references=GRID_REFERENCES, information=information,
               parameter_eig=[parameter_eig(a) for a in ANGLES], optima=optima,
               summary=dict(references_moving_from_zero=moved, gain_range=[min(gains), max(gains)]),
               checks=checks,
               settings=dict(prior_sd=GRID_PRIOR_SD, noise_sd=NOISE_SD, discrepancy='KL(reference || prediction)',
                             quadrature=settings, quick=args.quick),
               seconds=seconds)
    write_json(output, out, overwrite=args.overwrite)
    print('wrote', output)


if __name__ == '__main__':
    main()
