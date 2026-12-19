"""Realized information about the parameters and about the discrepancy for prior-predictive outcomes of the thermal example.

Supports Section 4.4 (the validation optimum gives more information about the
discrepancy than the parameter optimum for 96% of individual
prior-predictive outcomes) and Figure: thermal mechanism, panels (b)-(d)
(the representative outcome and the histograms of realized information).

1,000 outcomes are simulated: theta from the positive-truncated Gaussian
prior and one learning-noise value per outcome, shared by the three designs
compared (the low-EIG design, i.e. the candidate whose validation EIG is
closest to a tenth of the optimum, the parameter optimum and the validation
optimum, all read from results/thermal/exact.json). For each outcome and
design the exact posterior is computed on grids:
  parameters    on a 281 x 281 (k, c_v) grid over +-6.5 prior SDs (untruncated
                Gaussian prior weights); realized information = KL(posterior || prior);
  discrepancy   on the (k, f) grid of the quadrature (coarser: 200 x 851 points),
                folded to the density of |F - mu_ref|, which determines the KL
                discrepancy; realized information = KL(posterior || prior) of |F - mu_ref|.
The representative outcome has the median difference in realized
discrepancy information between the validation and parameter optima.

Output (results/thermal/realized_information.json): designs compared, mean
realized information, the fraction of outcomes with more discrepancy
information at the validation optimum, the representative outcome (index,
theta, learning observations), and the realized discrepancy information of
every outcome (for the histograms).

Run from the repository root, after exact.py:
    python experiments/thermal/realized_information.py
About 20 s on one core (``--quick``: 50 outcomes, output to work/quick/).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.stats import truncnorm

from gooed.exact import thermal as tx
from gooed.io import read_json, write_json

from thermal_setup import RESULTS, output_path, refuse_existing

N_OUTCOMES = 1000
SEED = 20261101
GRIDS = dict(n=281, span=6.5, nk=200, nf=851)   # (k, c_v) mesh and coarse (k, f) grid
ROLES = ('low', 'parameter', 'validation')


def compared_designs(exact) -> dict:
    """Indices of the low-EIG design, the parameter optimum and the validation optimum (initial reference)."""
    information = exact['shifts']['0']['information']
    parameter, validation = np.asarray(information['parameter']), np.asarray(information['validation'])
    best = int(np.argmax(validation))
    # Many candidates measure a nearly cooled slab; the comparator is the one
    # whose validation EIG is closest to a tenth of the optimum.
    low = int(np.argmin(np.abs(validation-0.1*validation[best])))
    return dict(low=low, parameter=int(np.argmax(parameter)), validation=best)


def kl_divergence(p, q) -> float:
    m = p > 0
    return float(np.sum(p[m]*np.log(p[m]/q[m])))


def outcomes(n: int, seed: int):
    """Prior parameters and learning noise of the prior-predictive outcomes."""
    rng = np.random.default_rng(seed)
    (mk, mc), (sk, sc) = tx.PRIOR_MEAN, tx.PRIOR_SCALE
    theta = np.column_stack((truncnorm.rvs(-mk/sk, np.inf, mk, sk, size=n, random_state=rng),
                             truncnorm.rvs(-mc/sc, np.inf, mc, sc, size=n, random_state=rng)))
    noise = rng.normal(0, tx.NOISE_SD, n)
    return theta, noise


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--exact', default=str(RESULTS/'exact.json'))
    parser.add_argument('--output', help='result file (default results/thermal/realized_information.json)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='50 outcomes; output to work/quick/')
    args = parser.parse_args()
    output = output_path(args, RESULTS/'realized_information.json')
    refuse_existing([output], args.overwrite)
    started = time.perf_counter()
    exact = read_json(args.exact)
    candidates = np.asarray(exact['designs'])
    indices = compared_designs(exact)
    mu = exact['shifts']['0']['reference_mean']
    n = 50 if args.quick else N_OUTCOMES
    theta, noise = outcomes(n, SEED)
    grids = tx.PosteriorGrids(mu, **GRIDS)
    store = {}
    for role in ROLES:
        design = tuple(float(v) for v in candidates[indices[role]])
        y = tx.learning_response(theta[:, 0], theta[:, 1], *design)+noise
        g_kc, g_kf = grids.learning_means(design)
        info_theta, info_z = np.empty(n), np.empty(n)
        for i, yi in enumerate(y):
            info_theta[i] = kl_divergence(grids.parameter_posterior(g_kc, yi).ravel(), grids.prior_kc.ravel())
            info_z[i] = kl_divergence(grids.discrepancy_posterior(g_kf, yi), grids.prior_z)
        store[role] = dict(y=y, info_theta=info_theta, info_z=info_z)
    difference = store['validation']['info_z']-store['parameter']['info_z']
    representative = int(np.argsort(difference)[n//2])
    fraction = float(np.mean(difference > 0))
    result = dict(
        design_indices=indices, designs={role: candidates[j] for role, j in indices.items()},
        reference_mean=mu,
        realized_mean={role: dict(theta=float(s['info_theta'].mean()), z=float(s['info_z'].mean()))
                       for role, s in store.items()},
        fraction_more_discrepancy_information_validation_vs_parameter=fraction,
        representative_outcome=dict(index=representative, theta=theta[representative],
                                    y={role: float(s['y'][representative]) for role, s in store.items()}),
        realized_discrepancy_information={role: s['info_z'] for role, s in store.items()},
        settings=dict(n_outcomes=n, seed=SEED, grids=GRIDS, quick=args.quick),
        seconds=time.perf_counter()-started)
    write_json(output, result, overwrite=args.overwrite)
    print(f'designs {indices}; fraction with more discrepancy information at the validation optimum {fraction:.3f}; '
          f'representative outcome {representative}')
    print(f'wrote {output} ({result["seconds"]:.0f} s)')


if __name__ == '__main__':
    main()
