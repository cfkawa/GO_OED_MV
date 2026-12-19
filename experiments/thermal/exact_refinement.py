"""Refinement check of the thermal quadrature.

Supports the statement of Section 4.4 and of the appendix "Thermal model and
exact calculations" that refining the quadrature changes the exact EIGs by
less than 1e-4 nats (no EIG changes in the fourth decimal place).

Two checks, against the paper values in results/thermal/exact.json and
results/thermal/exact_version2.json:
  grids            the (k, f) grid is refined from 400 x 1,701 to 800 x 3,401
                   points and the y spacing halved from 0.25 to 0.125 degC; the
                   parameter, predictive and validation EIGs of the nine
                   candidates are recomputed for the reference shifts 0, 20,
                   50 degC, and the validation EIG for the representative reference;
  reference_means  the step of the Version II reference-mean grid is halved
                   from 10 to 5 degC: the validation EIG is computed at the 62
                   midpoints 545, 555, ..., 1155 degC with the paper grids, and
                   the prospective EIG is recomputed with the weights of the
                   finer grid.

Output (results/thermal/exact_refinement.json): the refined values and the
largest absolute change for each check.

Run from the repository root, after exact.py and exact_version2.py:
    python experiments/thermal/exact_refinement.py                     # both checks
    python experiments/thermal/exact_refinement.py --checks grids
About 14 min on one core (grids about 9 min, reference means about 5 min);
``--quick`` checks two designs at shift 0 only (about 1 min, output to work/quick/).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from gooed.exact import thermal as tx
from gooed.io import read_json, write_json

from thermal_setup import RESULTS, designs, output_path, refuse_existing
from exact import QUANTITIES
from exact_version2 import MU_GRID, N_VALIDATION, mean_grid, validation_eigs

REFINED_GRID = dict(nk=800, nf=3401)
REFINED_DY = 0.125


def grid_check(exact, version2, candidates, shifts, indices=None, log=print) -> dict:
    indices = list(range(len(candidates))) if indices is None else list(indices)
    out = dict(settings=dict(REFINED_GRID, y_step=REFINED_DY), shifts={}, max_change={q: 0.0 for q in QUANTITIES})
    for shift in shifts:
        key = f'{shift:.0f}'
        mu = tx.reference_mean(shift)
        grid = tx.kf_grid(mu, **REFINED_GRID)
        rows = [tx.eigs(mu, tuple(candidates[j]), grid, dy=REFINED_DY) for j in indices]
        refined = {q: [row[q] for row in rows] for q in QUANTITIES}
        paper = {q: np.array(exact['shifts'][key]['information'][q])[indices] for q in QUANTITIES}
        change = {q: float(np.max(np.abs(np.array(refined[q])-paper[q]))) for q in QUANTITIES}
        out['shifts'][key] = dict(design_indices=indices, information=refined, max_change=change)
        for q in QUANTITIES:
            out['max_change'][q] = max(out['max_change'][q], change[q])
        log(f'shift {shift:.0f}: max change {change}', flush=True)
    if version2 is not None:
        mu = version2['representative_mean']
        grid = tx.kf_grid(mu, **REFINED_GRID)
        refined = [tx.eigs(mu, tuple(d), grid, dy=REFINED_DY)['validation'] for d in candidates]
        change = float(np.max(np.abs(np.array(refined)-np.array(version2['information']['representative']))))
        out['representative'] = dict(validation=refined, max_change=change)
        out['max_change']['validation'] = max(out['max_change']['validation'], change)
        log(f'representative reference: max change {change:.2e}', flush=True)
    out['max_change_overall'] = max(out['max_change'].values())
    return out


def reference_mean_check(version2, candidates, log=print) -> dict:
    first, last, step = MU_GRID
    midpoints = mean_grid(first+step/2, last-step/2, step)
    V_mid = validation_eigs(midpoints, candidates, log=log)
    V = np.asarray(version2['validation_eig_on_grid'])
    fine = np.concatenate([version2['mu_grid'], midpoints])
    order = np.argsort(fine)
    fine, V_fine = fine[order], np.vstack([V, V_mid])[order]
    weights, mass = tx.reference_mean_weights(fine, N_VALIDATION)
    refined = weights@V_fine
    change = np.abs(refined-np.array(version2['information']['version_II']))
    log(f'reference-mean step {step/2:g} degC: max change of the prospective EIG {change.max():.2e}', flush=True)
    return dict(step=step/2, midpoints=midpoints, validation_eig_at_midpoints=V_mid, version_II=refined,
                mean_density_mass_on_grid=mass, max_change=float(change.max()),
                argmax=int(np.argmax(refined)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--checks', nargs='+', choices=['grids', 'reference_means'], default=['grids', 'reference_means'])
    parser.add_argument('--exact', default=str(RESULTS/'exact.json'))
    parser.add_argument('--exact-version2', default=str(RESULTS/'exact_version2.json'))
    parser.add_argument('--output', help='result file (default results/thermal/exact_refinement.json)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='two designs at shift 0; output to work/quick/')
    args = parser.parse_args()
    output = output_path(args, RESULTS/'exact_refinement.json')
    refuse_existing([output], args.overwrite)
    started = time.perf_counter()
    exact = read_json(args.exact)
    candidates = designs()
    result = dict(settings=dict(checks=args.checks, quick=args.quick))
    if args.quick:
        result['grids'] = grid_check(exact, None, candidates, [0.0], indices=[1, 7])
    else:
        version2 = read_json(args.exact_version2)
        if 'grids' in args.checks:
            result['grids'] = grid_check(exact, version2, candidates, [0.0, 20.0, 50.0])
        if 'reference_means' in args.checks:
            result['reference_means'] = reference_mean_check(version2, candidates)
    result['seconds'] = time.perf_counter()-started
    write_json(output, result, overwrite=args.overwrite)
    print(f'wrote {output} ({result["seconds"]:.0f} s)')


if __name__ == '__main__':
    main()
