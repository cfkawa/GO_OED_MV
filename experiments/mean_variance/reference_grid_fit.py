"""Kernel and BA estimates for the reference grid of the mean-and-variance example (Section 4.3).

Prior covariance diag(1.21, 1), nine Gaussian references (means {0, 1, 2},
SDs {0.5, 1, 2}), nine learning angles, KL discrepancy. For each reference,
angle and training count (4,096 and 16,384 pairs) the likelihood-kernel
estimator (k in {32, ..., 2048} by tuning log likelihood) and the BA estimator
are fitted with 4,096 tuning pairs and evaluated on 32,768 independent pairs
with the exact learning marginal N(0, a^T Sigma a + 0.09). Three repetitions
(seeds 6301709 + 100003 r) give Figure "reference-grid estimators" and the
recovery counts quoted in Section 4.3 (BA 27 of 27 at both counts; kernel 23
and 25 of 27, with mean selection losses 0.00032 and 0.00007 nats).

Pools and seeds. The parameter draws and the
standardized noise come from the streams (seed, 'reference-grid', role,
'theta' | 'noise') with roles 'train' (16,384 rows; the 4,096 budget is its
prefix), 'tune' and 'evaluation'; they are shared by all angles and
references. BA seed: ``derived_seed(seed, 'BA', reference id, design index, n)``.

Usage, from the repository root:
    python experiments/mean_variance/reference_grid_fit.py fit --repetition R    # R = 0, 1, 2 (can run in parallel)
    python experiments/mean_variance/reference_grid_fit.py summarize
``fit`` writes ``results/mean_variance/reference_grid/repeat-R.json`` (one row
per reference, angle and training count: kernel k and tuning scores, BA
training record, estimate statistics). ``summarize`` combines the repetitions
with ``reference_grid_exact.json`` into
``results/mean_variance/reference_grid_estimates.json``: per reference, method
and training count the curves per repetition, their mean and SE, the selected
angles, and the selection losses against the exact maximizer; plus the
recovery counts. ``--quick`` runs tiny budgets and writes under ``work/quick/``;
``summarize --quick`` combines the quick repetitions that exist (and reads
the quick ``reference_grid_exact.json``).

Runtime: 21-34 min per repetition on one core; ``summarize`` about a second.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.stats import norm

from gooed.estimators.likelihood_kernel import WIDE_K_GRID, tune_kernel
from gooed.estimators.variational import BA_OPTIONS, fit_ba
from gooed.exact.mean_variance import ANGLES, NOISE_SD, kl_discrepancy
from gooed.io import read_json, write_json
from gooed.rng import REPETITION_STRIDE, derived_seed, named_rng

from mean_variance_setup import (GRID_PRIOR_SD, GRID_REFERENCES, GRID_SEED, between_repetition_sd, estimate_stats,
                                 output_path, summary_repetitions)

METHODS = ('kernel', 'ba')
PAPER = dict(levels=[4096, 16384], n_tune=4096, n_eval=32768, k_grid=WIDE_K_GRID, ba=BA_OPTIONS)
QUICK = dict(levels=[512, 1024], n_tune=512, n_eval=2048, k_grid=WIDE_K_GRID, ba=dict(BA_OPTIONS, epochs=5, patience=5))
PRIOR_COV = np.diag(GRID_PRIOR_SD**2)


def latent_pool(seed: int, role: str, n: int) -> dict:
    """Prior draws and standardized noise of one pool; 'reference-grid' is the stream key."""
    return dict(theta=named_rng(seed, 'reference-grid', role, 'theta').normal(size=(n, 2))*GRID_PRIOR_SD,
                noise=named_rng(seed, 'reference-grid', role, 'noise').normal(size=n))


def fit_repetition(repeat: int, cfg: dict, design_indices=None, reference_ids=None, log=print) -> dict:
    """All rows of one repetition (or of the given designs and references)."""
    seed = GRID_SEED+REPETITION_STRIDE*repeat
    started = time.perf_counter()
    pools = {role: latent_pool(seed, role, n) for role, n in
             [('train', max(cfg['levels'])), ('tune', cfg['n_tune']), ('evaluation', cfg['n_eval'])]}
    rows = []
    for d, angle in enumerate(ANGLES):
        if design_indices is not None and d not in design_indices:
            continue
        a = np.array([np.cos(angle), np.sin(angle)])
        means = {role: p['theta']@a for role, p in pools.items()}
        y = {role: means[role]+NOISE_SD*p['noise'] for role, p in pools.items()}
        log_marginal = norm.logpdf(y['evaluation'], scale=np.sqrt(float(a@PRIOR_COV@a+NOISE_SD**2)))
        for ref in GRID_REFERENCES:
            if reference_ids is not None and ref['id'] not in reference_ids:
                continue
            z = {role: kl_discrepancy(p['theta'], ref['mean'], ref['sd']) for role, p in pools.items()}
            for n in cfg['levels']:
                tick = time.perf_counter()
                row = dict(reference=ref['id'], design_index=d, angle=float(angle), n_train=n)
                kernel = tune_kernel(z['train'][:n], means['train'][:n], z['tune'], y['tune'], NOISE_SD,
                                     k_grid=cfg['k_grid'])
                utility = kernel.log_prob(z['evaluation'], y['evaluation'])-log_marginal
                row['kernel'] = dict(selected_k=kernel.k, k_trials=kernel.k_trials,
                                     k_at_grid_end=kernel.k_at_grid_end, estimate=estimate_stats(utility))
                ba = fit_ba(z['train'][:n], y['train'][:n], z['tune'], y['tune'],
                            seed=derived_seed(seed, 'BA', ref['id'], d, n), **cfg['ba'])
                utility = ba.log_prob(z['evaluation'], y['evaluation'])-log_marginal
                row['ba'] = dict(ba.summary(), estimate=estimate_stats(utility))
                rows.append(row)
                log(f'repeat {repeat} {ref["id"]} design {d} n={n}: kernel {row["kernel"]["estimate"]["mean"]:.5f} '
                    f'(k={kernel.k}), BA {row["ba"]["estimate"]["mean"]:.5f}, {time.perf_counter()-tick:.1f} s',
                    flush=True)
    return dict(repeat=repeat, seed=seed, rows=rows, seconds=time.perf_counter()-started)


def summarize(parts: list, exact: dict, levels) -> dict:
    curves, recovery = [], {}
    rows = [{(r['reference'], r['design_index'], r['n_train']): r for r in part['rows']} for part in parts]
    for method in METHODS:
        for n in levels:
            hits, losses, adjacent = 0, [], True
            for ref in exact['references']:
                curve = np.asarray(exact['information'][ref['id']])
                best = int(np.argmax(curve))
                values = np.array([[index[ref['id'], j, n][method]['estimate']['mean'] for j in range(len(curve))]
                                   for index in rows])
                selected = values.argmax(axis=1)
                loss = curve.max()-curve[selected]
                hits += int(np.sum(selected == best))
                losses.extend(loss.tolist())
                adjacent &= bool(np.all(np.abs(selected-best) <= 1))
                curves.append(dict(reference=ref['id'], method=method, n_train=n, values=values,
                                   mean=values.mean(axis=0),
                                   standard_error=between_repetition_sd(values)/np.sqrt(len(values)),
                                   selected_indices=selected, exact_index=best, selection_loss=loss,
                                   rmse_by_repetition=np.sqrt(np.mean((values-curve)**2, axis=1))))
            recovery[f'{method}:{n}'] = dict(recovered=hits, comparisons=len(losses),
                                             mean_selection_loss=float(np.mean(losses)),
                                             misses_adjacent=adjacent)
    return dict(curves=curves, recovery=recovery)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['fit', 'summarize'])
    parser.add_argument('--repetition', type=int, choices=[0, 1, 2], help='repetition r to fit')
    parser.add_argument('--repetitions', type=int,
                        help='summarize repetitions 0, ..., N-1 (default: 0, 1, 2; with --quick, those that exist)')
    parser.add_argument('--exact', help='default results/mean_variance/reference_grid_exact.json')
    parser.add_argument('--output', help='result file (defaults in the module docstring)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='tiny budgets, output under work/quick/')
    args = parser.parse_args()
    cfg = QUICK if args.quick else PAPER
    settings = dict(cfg, k_grid=list(cfg['k_grid']), prior_sd=GRID_PRIOR_SD, noise_sd=NOISE_SD,
                    references=GRID_REFERENCES, angles=ANGLES, base_seed=GRID_SEED,
                    repetition_stride=REPETITION_STRIDE, marginal='exact N(0, a^T Sigma a + 0.09)',
                    quick=args.quick)
    if args.stage == 'fit':
        if args.repetition is None:
            parser.error('fit needs --repetition')
        output = output_path(args.output, f'reference_grid/repeat-{args.repetition}.json', args.quick)
        if output.exists() and not args.overwrite:
            parser.error(f'{output} exists; pass --overwrite to replace it.')
        result = fit_repetition(args.repetition, cfg)
        write_json(output, dict(description='Kernel and BA estimates for the mean-and-variance reference grid, '
                                            'one repetition.', settings=settings, **result),
                   overwrite=args.overwrite)
        print('wrote', output)
        return
    repetitions = summary_repetitions('reference_grid', args.repetitions, args.quick)
    parts = [read_json(output_path(None, f'reference_grid/repeat-{r}.json', args.quick)) for r in repetitions]
    exact = read_json(output_path(args.exact, 'reference_grid_exact.json', args.quick))
    result = dict(description='Kernel and BA utility curves for the mean-and-variance reference grid over '
                              'three repetitions, with selections against the exact KL objectives.',
                  designs=ANGLES, references=GRID_REFERENCES, settings=settings,
                  **summarize(parts, exact, cfg['levels']),
                  # Fits whose selected k is the largest value of the grid (tuning not bracketed).
                  kernel_fits_at_grid_end=sum(r['kernel']['k_at_grid_end'] for p in parts for r in p['rows']),
                  repetition_seeds=[p['seed'] for p in parts], fit_seconds=[p['seconds'] for p in parts])
    output = output_path(args.output, 'reference_grid_estimates.json', args.quick)
    write_json(output, result, overwrite=args.overwrite)
    for key, value in result['recovery'].items():
        print(f'{key:13s} recovered {value["recovered"]}/{value["comparisons"]}, mean selection loss '
              f'{value["mean_selection_loss"]:.5f}, misses adjacent: {value["misses_adjacent"]}')
    print('wrote', output)


if __name__ == '__main__':
    main()
