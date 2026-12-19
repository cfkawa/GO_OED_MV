"""Exact information quantities of the linear-Gaussian example (Section 4.2).

Computes, for the nine candidate angles xi = linspace(0, pi/2, 9) and on a
grid of 91 angles (one per degree) for the figure "Linear-Gaussian example"
(linear-gaussian-mechanism.pdf):

* the parameter EIG, (1/2) log(det C0 / det C_xi), and the signed-discrepancy
  EIG, (1/2) log(b^T C0 b / b^T C_xi b), in closed form; the predictive EIG
  equals the signed one (the predicted validation distribution is fixed by
  b^T theta);
* the KL-discrepancy EIG I(|S|; Y), S = b^T theta, by a Riemann sum on a
  1401 x 1201 grid of (S, Y) over +/- 7 SDs (the values quoted in Section 4.2),
  and, as a cross-check at the candidates, by Gauss-Hermite quadrature of
  order 1,024 (the reference of the forward-estimator check);
* the posterior SD of b^T theta (outcome independent), the optima among the
  candidates, and the prior and posterior covariances behind the 95% regions
  of the figure (chi-square quantile 5.991) at xi = 0, pi/8, pi/2.

Usage (from the repository root):

    python experiments/linear_gaussian/exact_values.py

writes results/linear_gaussian/exact.json (keys: ``designs`` (radians),
``information`` {parameter, signed, kl, kl_gauss_hermite: lists over designs},
``posterior_sd_signed``, ``prior_sd_signed``, ``optima``, ``differences``,
``curves`` {angles, parameter, signed, kl}, ``regions``, ``settings``).
No random numbers are used. Runtime about 5 s on one core.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from gooed.exact import linear_gaussian as lg
from gooed.io import repo_root, write_json
from gooed.models import make_model

N_CANDIDATES = 9
N_CURVE = 91
GRID = dict(n_s=1401, n_y=1201, half_width_sd=7)
GAUSS_HERMITE_ORDER = 1024
CHI2_95 = 5.991  # 95% quantile of the chi-square distribution with two degrees of freedom
REGION_DESIGNS = {'0': 0., 'pi/8': np.pi/8, 'pi/2': np.pi/2}
RESULT = Path('results/linear_gaussian/exact.json')


def signed_sd(cov) -> float:
    b = lg.PREDICTION_VECTOR
    return float(np.sqrt(b @ cov @ b))


def compute() -> dict:
    model = make_model('linear_gaussian')
    designs = np.linspace(0, np.pi/2, N_CANDIDATES)
    grid = np.linspace(0, np.pi/2, N_CURVE)
    kl = lambda xi: lg.kl_eig_grid(xi, n_s=GRID['n_s'], n_y=GRID['n_y'])
    information = dict(parameter=[float(lg.parameter_eig_angle(x)) for x in designs],
                       signed=[float(lg.signed_eig_angle(x)) for x in designs],
                       kl=[kl(x) for x in designs],
                       kl_gauss_hermite=[lg.kl_eig(model, [x], order=GAUSS_HERMITE_ORDER) for x in designs])
    optima = {}
    for name in ('parameter', 'signed', 'kl'):
        i = int(np.argmax(information[name]))
        optima[name] = dict(index=i, angle=float(designs[i]), degrees=float(np.degrees(designs[i])))
    # From the parameter optimum xi = 0 (index 0) to the validation optimum xi = pi/8 (index 2).
    p, s, k = information['parameter'], information['signed'], information['kl']
    differences = dict(parameter_given_up=p[0]-p[2], signed_gained=s[2]-s[0], kl_gained=k[2]-k[0])
    curves = dict(angles=grid.tolist(),
                  parameter=[float(lg.parameter_eig_angle(x)) for x in grid],
                  signed=[float(lg.signed_eig_angle(x)) for x in grid],
                  kl=[kl(x) for x in grid])
    regions = dict(chi2_quantile=CHI2_95, prior_covariance=lg.PRIOR_COV.tolist(),
                   prior_sd_signed=signed_sd(lg.PRIOR_COV),
                   posterior_covariance={name: lg.posterior_covariance(x).tolist() for name, x in REGION_DESIGNS.items()},
                   posterior_sd_signed={name: signed_sd(lg.posterior_covariance(x)) for name, x in REGION_DESIGNS.items()})
    settings = dict(prior_covariance=lg.PRIOR_COV.tolist(), prediction_vector=lg.PREDICTION_VECTOR.tolist(),
                    noise_sd=lg.NOISE_SD, validation_sd=lg.VALIDATION_SD, reference=[0., lg.VALIDATION_SD],
                    kl_grid=GRID, gauss_hermite_order=GAUSS_HERMITE_ORDER,
                    candidates=f'linspace(0, pi/2, {N_CANDIDATES})', curve=f'linspace(0, pi/2, {N_CURVE})')
    return dict(designs=designs.tolist(), information=information,
                posterior_sd_signed=[signed_sd(lg.posterior_covariance(x)) for x in designs],
                prior_sd_signed=signed_sd(lg.PRIOR_COV), optima=optima, differences=differences,
                curves=curves, regions=regions, settings=settings)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--output', help='result JSON (default: results/linear_gaussian/exact.json)')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    output = Path(args.output) if args.output else repo_root()/RESULT
    if output.exists() and not args.overwrite:
        parser.error(f'{output} exists; pass --overwrite to replace it.')
    result = compute()
    write_json(output, result, overwrite=args.overwrite)
    info = result['information']
    print(f'{"angle":>8} {"parameter":>10} {"signed":>8} {"KL":>8} {"KL (GH)":>8} {"post. SD":>8}')
    for i, x in enumerate(result['designs']):
        print(f'{np.degrees(x):8.2f} {info["parameter"][i]:10.5f} {info["signed"][i]:8.5f} {info["kl"][i]:8.5f} '
              f'{info["kl_gauss_hermite"][i]:8.5f} {result["posterior_sd_signed"][i]:8.4f}')
    print('prior SD of b^T theta:', f'{result["prior_sd_signed"]:.4f}')
    print('optima (degrees):', {k: v['degrees'] for k, v in result['optima'].items()})
    print('differences:', {k: round(v, 5) for k, v in result['differences'].items()})
    print(f'wrote {output}')


if __name__ == '__main__':
    sys.exit(main())
