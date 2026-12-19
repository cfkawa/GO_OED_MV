"""Exact prospective (Version II) and representative-reference EIGs of the thermal example.

Supports Section 4.4 (prospective validation references: exact prospective
EIG 0.363 nats and representative-reference EIG 0.255 nats at the selected
design (50 mm, 357.6 s), both maximized there), Figure: thermal Version II
(open markers and dotted lines), and the appendix statement that reference
means from 540 to 1160 degC cover 99.98% of their distribution.

Each prospective scenario forms a Gaussian reference from 30 validation
observations; the KL discrepancy depends on the scenario only through the
sample mean, so the prospective EIG is U_II(xi) = sum_i w_i V_xi(mu_i), where
V_xi(mu) is the exact validation EIG for reference mean mu (SD 10) on the
grid mu = 540, 550, ..., 1160 degC and w_i are the renormalized quadrature
weights of the sample-mean density (``gooed.exact.thermal.reference_mean_weights``).
The representative reference is N(F(0.06187, 402250), 10^2), centred on the
response at the prior locations (817.51 degC).

Output (results/thermal/exact_version2.json):
  designs                     the nine (L, t)
  information                 {version_II, representative} -> list over designs (nats)
  argmax                      {version_II, representative} -> design index
  representative_mean         F at the prior locations (degC)
  mu_grid, weights            reference-mean grid and its quadrature weights
  mean_density_mass_on_grid   probability of the reference mean on the grid before renormalization
  validation_eig_on_grid      V[i][j] = validation EIG for mu_grid[i] at design j
  settings                    grid and quadrature settings
  prior_mass_outside_window   only with --window-mass: prior probability of F
                              outside the quadrature window [mu - 500, mu + 1200]
                              degC, per entry of mu_grid and for the
                              representative reference (a diagnostic; see
                              ``gooed.exact.thermal.kf_grid``)

Run from the repository root:
    python experiments/thermal/exact_version2.py
About 11 min on one core (``--quick``: three reference means and coarse grids, a few seconds).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from gooed.exact import thermal as tx
from gooed.io import write_json

from thermal_setup import RESULTS, designs, output_path, refuse_existing

N_VALIDATION = 30
MU_GRID = (540.0, 1160.0, 10.0)        # first, last, step (degC)


def mean_grid(first, last, step) -> np.ndarray:
    return np.arange(first, last+1e-9, step)


def validation_eigs(mus, candidates, grid_settings=None, log=print) -> np.ndarray:
    """V[i, j]: exact validation EIG for reference mean mus[i] at design j."""
    grid_settings = grid_settings or {}
    V = np.zeros((len(mus), len(candidates)))
    for i, mu in enumerate(mus):
        grid = tx.kf_grid(mu, **grid_settings)
        for j, d in enumerate(candidates):
            V[i, j] = tx.eigs(mu, tuple(d), grid)['validation']
        log(f'mu={mu:.0f}: ' + ' '.join(f'{v:.4f}' for v in V[i]), flush=True)
    return V


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--output', help='result file (default results/thermal/exact_version2.json)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='coarse check; output to work/quick/')
    parser.add_argument('--window-mass', action='store_true',
                        help='also record the prior mass of F outside the quadrature window (a diagnostic)')
    args = parser.parse_args()
    output = output_path(args, RESULTS/'exact_version2.json')
    refuse_existing([output], args.overwrite)
    started = time.perf_counter()
    candidates = designs()
    mus = mean_grid(*MU_GRID) if not args.quick else mean_grid(800.0, 900.0, 50.0)
    grid_settings = dict(nk=100, nf=426) if args.quick else {}
    V = validation_eigs(mus, candidates, grid_settings)
    weights, mass = tx.reference_mean_weights(mus, N_VALIDATION)
    version_2 = weights@V
    representative_mean = tx.representative_reference_mean()
    grid = tx.kf_grid(representative_mean, **grid_settings)
    representative = [tx.eigs(representative_mean, tuple(d), grid)['validation'] for d in candidates]
    window_mass = None
    if args.window_mass:
        window_mass = dict(mu_grid=[tx.prior_mass_outside_window(mu) for mu in mus],
                           representative=tx.prior_mass_outside_window(representative_mean))
    result = dict(
        designs=candidates,
        information=dict(version_II=version_2, representative=representative),
        argmax=dict(version_II=int(np.argmax(version_2)), representative=int(np.argmax(representative))),
        representative_mean=representative_mean, mu_grid=mus, weights=weights,
        mean_density_mass_on_grid=mass, validation_eig_on_grid=V,
        settings=dict(model='thermal', discrepancy='kl', reference_sd=tx.REFERENCE_SD, n_validation=N_VALIDATION,
                      mu_grid=dict(first=float(mus[0]), last=float(mus[-1]), step=float(mus[1]-mus[0])),
                      mean_density_grid=dict(nk=400, nf=3401, r_lo=-900.0, r_hi=1500.0), quick=args.quick,
                      quadrature='paper grids of gooed.exact.thermal (see results/thermal/exact.json)'),
        seconds=time.perf_counter()-started)
    if window_mass is not None:
        result['prior_mass_outside_window'] = window_mass
        print(f'largest prior mass outside the quadrature window: {max(window_mass["mu_grid"]):.2e} '
              f'(reference mean {mus[int(np.argmax(window_mass["mu_grid"]))]:.0f} degC)')
    write_json(output, result, overwrite=args.overwrite)
    print(f'mass of the reference-mean density on the grid: {mass:.6f}')
    for d, u, v in zip(candidates, version_2, representative):
        print(f'  {d.tolist()}: Version II={u:.5f}  representative={v:.5f}')
    print(f'wrote {output} ({result["seconds"]:.0f} s)')


if __name__ == '__main__':
    main()
