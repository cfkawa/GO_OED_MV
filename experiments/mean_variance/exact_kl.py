"""Exact KL-discrepancy EIG of the mean-and-variance example (Section 4.3).

Computes the expected information gain of the KL validation discrepancy at the
nine learning angles k pi / 16 by coarea quadrature (score 512, observation
320, level set 128 nodes per piece, observation bound 12), and the independent
Gauss-Hermite check (outer 128, noise 48, level set 64). These are the exact
KL values of Figure "mean-and-variance objectives" (0.284 nats at 0 and 0.367
at pi/2; the check agrees within 5.54e-5), and the reference values for the
mean-and-variance rows of the estimator-accuracy table. The parameter and
predictive EIG, log(1 + 0.3^-2) / 2 = 1.247 at every angle, is stored too.

Output (default ``results/mean_variance/exact_kl.json``):
  designs        the nine angles (radians);
  information    {"kl": EIG per angle, "parameter": parameter (= predictive) EIG per angle};
  quadrature     score and joint-density masses of the coarea quadrature (should be 1);
  gauss_hermite_check  {"information": per angle, "max_abs_difference": vs coarea};
  settings       model and quadrature settings.

Run from the repository root:
    python experiments/mean_variance/exact_kl.py [--quick] [--output FILE] [--overwrite]
About 20 s for the coarea quadrature and 1.4 min for the check on one core.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from gooed.exact import mean_variance as mv
from gooed.exact.linear_gaussian import parameter_eig
from gooed.io import write_json
from gooed.models import make_model

from mean_variance_setup import output_path

PAPER = dict(score_order=512, observation_order=320, inner_order=128, bound=12.)
CHECK = dict(outer_order=128, noise_order=48, inner_order=64)
QUICK = dict(score_order=64, observation_order=96, inner_order=32, bound=12.)
QUICK_CHECK = dict(outer_order=16, noise_order=12, inner_order=16)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', help='result file (default results/mean_variance/exact_kl.json)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='low quadrature orders, output under work/quick/')
    args = parser.parse_args()
    output = output_path(args.output, 'exact_kl.json', args.quick)
    settings, check = (QUICK, QUICK_CHECK) if args.quick else (PAPER, CHECK)

    model = make_model('mean_variance')
    started = time.perf_counter()
    coarea = mv.kl_eig_coarea(mv.ANGLES, noise_sd=model.noise_sd, **settings)
    coarea_seconds = time.perf_counter()-started
    print('coarea KL EIG:', np.round(coarea['information'], 6), f'({coarea_seconds:.1f} s)', flush=True)
    started = time.perf_counter()
    gh = mv.kl_eig_gauss_hermite(mv.ANGLES, noise_sd=model.noise_sd, **check)
    gh_seconds = time.perf_counter()-started
    difference = float(np.max(np.abs(gh-coarea['information'])))
    print('Gauss-Hermite check:', np.round(gh, 6), f'max difference {difference:.3g} ({gh_seconds:.1f} s)', flush=True)

    result = dict(
        description='Exact EIG of the KL validation discrepancy, mean-and-variance example, by coarea quadrature.',
        designs=mv.ANGLES,
        information=dict(kl=coarea['information'],
                         parameter=[parameter_eig(model, [xi]) for xi in mv.ANGLES]),
        quadrature=dict(score_mass=coarea['score_mass'], joint_mass=coarea['joint_mass']),
        gauss_hermite_check=dict(settings=check, information=gh, max_abs_difference=difference),
        settings=dict(model='mean_variance', prior='N(0, I)', noise_sd=model.noise_sd,
                      reference=model.default_reference, coarea=settings, quick=args.quick),
        seconds=dict(coarea=coarea_seconds, gauss_hermite=gh_seconds))
    write_json(output, result, overwrite=args.overwrite)
    print('wrote', output)


if __name__ == '__main__':
    main()
