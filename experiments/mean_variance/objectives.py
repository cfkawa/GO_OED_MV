"""Estimated KL, area and Kolmogorov objectives of the mean-and-variance example (Section 4.3).

For each of the nine learning angles, two training budgets (16,384 and 65,536
pairs, called 'medium' and 'large') and three validation discrepancies (KL,
area, Kolmogorov against the reference N(0, 1)), fits the likelihood-kernel
estimator (k in {32, ..., 2048} by tuning log likelihood) and the BA estimator
on forward-simulated pairs, and evaluates both on 131,072 independent pairs
with the exact learning marginal N(0, 1.09). Three repetitions (seeds 3518279,
3618282, 3718285) give the curves, error bands and selections of Figure
"mean-and-variance objectives" and the RMSEs quoted in Section 4.3.

Pools and seeds:
* training and tuning pairs: ``forward_pool(model, [xi], n, seed, 'train'|'tune')``,
  the pools of the estimator-accuracy study (shared by all angles, budgets and
  discrepancies; the 16,384 pool is a prefix of the 65,536 pool);
* evaluation pairs: ``forward_pool(model, [xi], 131072, seed, 'objective-evaluation-v1')``;
* BA seeds: for the area and Kolmogorov discrepancies,
  ``derived_seed(seed, 'mean-variance-objectives', metric, design_index, budget, 'ba')``;
  the KL BA fits are the estimator-accuracy study's fits at the same design
  and budget (torch seed = repetition seed), refitted here.

Usage, from the repository root:
    python experiments/mean_variance/objectives.py fit --repetition R      # R = 0, 1, 2 (can run in parallel)
    python experiments/mean_variance/objectives.py summarize
``fit`` writes ``results/mean_variance/objectives/repeat-R.json`` (one row per
angle, budget and discrepancy: kernel k and tuning scores, BA training record,
estimate statistics on the 131,072 evaluation pairs and on their first 65,536).
``summarize`` combines the three repetitions with the exact values
(``exact_kl.json``, ``exact_area_ks.json``) into
``results/mean_variance/objectives.json``: for each discrepancy, budget and
method the curves per repetition, their mean, between-repetition SD and SE of
the mean, the selected angles, the selected k, and the RMSE against the exact
EIGs. ``--quick`` runs tiny budgets and writes under ``work/quick/``;
``summarize --quick`` combines the quick repetitions that exist.

Runtime: 36-39 min per repetition on one core (BA fits dominate); ``summarize`` about a second.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.stats import norm

from gooed.discrepancies import gaussian_area, gaussian_ks
from gooed.estimators.likelihood_kernel import WIDE_K_GRID, tune_kernel
from gooed.estimators.variational import BA_OPTIONS, fit_ba
from gooed.exact.mean_variance import ANGLES, kl_discrepancy
from gooed.io import read_json, write_json
from gooed.models import make_model
from gooed.rng import REPETITION_STRIDE, derived_seed
from gooed.simulation import ForwardPoolCache, forward_pool

from mean_variance_setup import between_repetition_sd, estimate_stats, output_path, summary_repetitions

METRICS = ('kl', 'area', 'ks')
METHODS = ('kernel', 'ba')
SEED = 3518279
PAPER = dict(levels={'medium': 16384, 'large': 65536}, n_tune=4096, n_eval=131072, prefix=65536,
             k_grid=WIDE_K_GRID, ba=BA_OPTIONS)
QUICK = dict(levels={'medium': 1024, 'large': 2048}, n_tune=512, n_eval=4096, prefix=2048,
             k_grid=WIDE_K_GRID, ba=dict(BA_OPTIONS, epochs=5, patience=5))


def scores(theta) -> dict:
    """KL, area and Kolmogorov discrepancies of N(theta_1, exp(theta_2)) from N(0, 1)."""
    theta = np.asarray(theta, dtype=float)
    m, sd = theta[:, 0], np.exp(.5*theta[:, 1])
    return dict(kl=kl_discrepancy(theta), area=gaussian_area(0., 1., m, sd), ks=gaussian_ks(0., 1., m, sd))


def fit_design(model, d: int, seed: int, cfg: dict, log=print, *, pool_cache=None) -> list:
    """Kernel and BA estimates at angle index ``d`` for every budget and discrepancy."""
    angle = ANGLES[d]
    rows = []
    evaluation = forward_pool(model, [angle], cfg['n_eval'], seed, 'objective-evaluation-v1', cache=pool_cache)
    z_eval = scores(evaluation['theta'])
    # Exact learning marginal N(0, 1 + 0.3^2) at every angle.
    log_marginal = norm.logpdf(evaluation['y'], scale=np.sqrt(1.09))
    for level, n in cfg['levels'].items():
        train = forward_pool(model, [angle], n, seed, 'train', cache=pool_cache)
        tune = forward_pool(model, [angle], cfg['n_tune'], seed, 'tune', cache=pool_cache)
        z_train, z_tune = scores(train['theta']), scores(tune['theta'])
        for metric in METRICS:
            row = dict(design_index=d, angle=float(angle), level=level, n_train=n, metric=metric)
            tick = time.perf_counter()
            kernel = tune_kernel(z_train[metric], train['means'], z_tune[metric], tune['y'],
                                 model.noise_sd, k_grid=cfg['k_grid'])
            fit_seconds = time.perf_counter()-tick
            utility = kernel.log_prob(z_eval[metric], evaluation['y'])-log_marginal
            row['kernel'] = dict(selected_k=kernel.k, k_trials=kernel.k_trials,
                                 k_at_grid_end=kernel.k_at_grid_end, fit_seconds=fit_seconds,
                                 estimates={str(size): estimate_stats(utility[:size])
                                            for size in (cfg['prefix'], cfg['n_eval'])})
            if metric == 'kl':
                # Same fit as the estimator-accuracy study at this design and
                # budget: its discrepancies are forward_pool's KL values
                # (equal to kl_discrepancy up to 3e-14) and its torch seed is
                # the repetition seed.
                ba = fit_ba(train['z'], train['y'], tune['z'], tune['y'], seed=seed, **cfg['ba'])
            else:
                ba_seed = derived_seed(seed, 'mean-variance-objectives', metric, d, level, 'ba')
                ba = fit_ba(z_train[metric], train['y'], z_tune[metric], tune['y'], seed=ba_seed, **cfg['ba'])
            utility = ba.log_prob(z_eval[metric], evaluation['y'])-log_marginal
            row['ba'] = dict(ba.summary(), estimates={str(size): estimate_stats(utility[:size])
                                                      for size in (cfg['prefix'], cfg['n_eval'])})
            rows.append(row)
            log(f'design {d} {level} {metric}: kernel '
                f'{row["kernel"]["estimates"][str(cfg["n_eval"])]["mean"]:.5f} (k={kernel.k}), BA '
                f'{row["ba"]["estimates"][str(cfg["n_eval"])]["mean"]:.5f}, '
                f'{time.perf_counter()-tick:.1f} s', flush=True)
    return rows


def fit_repetition(repeat: int, cfg: dict, log=print) -> dict:
    seed = SEED+REPETITION_STRIDE*repeat
    started = time.perf_counter()
    model = make_model('mean_variance')
    pool_cache = ForwardPoolCache(model, seed)
    rows = [row for d in range(len(ANGLES))
            for row in fit_design(model, d, seed, cfg, log, pool_cache=pool_cache)]
    return dict(repeat=repeat, seed=seed, rows=rows, seconds=time.perf_counter()-started)


def summarize(parts: list, exact: dict, n_eval: int, prefix: int) -> dict:
    """Curves, selections and RMSEs over repetitions for each discrepancy, budget and method."""
    groups = {}
    for metric in METRICS:
        reference = np.asarray(exact[metric])
        for level in parts[0]['settings']['levels']:
            for method in METHODS:
                curves, prefix_curves, se, ks = [], [], [], []
                for part in parts:
                    rows = sorted((r for r in part['rows'] if r['metric'] == metric and r['level'] == level),
                                  key=lambda r: r['design_index'])
                    curves.append([r[method]['estimates'][str(n_eval)]['mean'] for r in rows])
                    prefix_curves.append([r[method]['estimates'][str(prefix)]['mean'] for r in rows])
                    se.append([r[method]['estimates'][str(n_eval)]['se'] for r in rows])
                    if method == 'kernel':
                        ks.append([r['kernel']['selected_k'] for r in rows])
                curves = np.asarray(curves)
                mean = curves.mean(axis=0)
                sd = between_repetition_sd(curves)
                selected = np.argmax(curves, axis=1)
                group = dict(curves=curves, mean_curve=mean, between_repetition_sd=sd,
                             standard_error=sd/np.sqrt(len(curves)), evaluation_se=se,
                             prefix_curves=prefix_curves, selected_indices=selected,
                             mean_selected_index=int(np.argmax(mean)), exact_selected_index=int(np.argmax(reference)),
                             rmse=float(np.sqrt(np.mean((curves-reference)**2))),
                             bias=float(np.mean(curves-reference)),
                             selected_regret=reference.max()-reference[selected])
                if ks:
                    group['selected_k'] = ks
                groups[f'{metric}:{level}:{method}'] = group
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['fit', 'summarize'])
    parser.add_argument('--repetition', type=int, choices=[0, 1, 2], help='repetition r to fit')
    parser.add_argument('--repetitions', type=int,
                        help='summarize repetitions 0, ..., N-1 (default: 0, 1, 2; with --quick, those that exist)')
    parser.add_argument('--exact-kl', help='default results/mean_variance/exact_kl.json')
    parser.add_argument('--exact-area-ks', help='default results/mean_variance/exact_area_ks.json')
    parser.add_argument('--output', help='result file (defaults in the module docstring)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='tiny budgets, output under work/quick/')
    args = parser.parse_args()
    cfg = QUICK if args.quick else PAPER
    settings = dict(levels=cfg['levels'], n_tune=cfg['n_tune'], n_eval=cfg['n_eval'], prefix=cfg['prefix'],
                    k_grid=list(cfg['k_grid']), ba=cfg['ba'], angles=ANGLES, base_seed=SEED,
                    repetition_stride=REPETITION_STRIDE, marginal='exact N(0, 1.09)', quick=args.quick)
    if args.stage == 'fit':
        if args.repetition is None:
            parser.error('fit needs --repetition')
        output = output_path(args.output, f'objectives/repeat-{args.repetition}.json', args.quick)
        if output.exists() and not args.overwrite:
            parser.error(f'{output} exists; pass --overwrite to replace it.')
        result = fit_repetition(args.repetition, cfg)
        write_json(output, dict(description='Kernel and BA objective estimates, mean-and-variance example, one repetition.',
                                settings=settings, **result), overwrite=args.overwrite)
        print('wrote', output)
        return
    repetitions = summary_repetitions('objectives', args.repetitions, args.quick)
    parts = [read_json(output_path(None, f'objectives/repeat-{r}.json', args.quick)) for r in repetitions]
    exact_kl = read_json(output_path(args.exact_kl, 'exact_kl.json', False))
    exact_mc = read_json(output_path(args.exact_area_ks, 'exact_area_ks.json', False))
    exact = dict(kl=exact_kl['information']['kl'], area=exact_mc['information']['area'], ks=exact_mc['information']['ks'])
    groups = summarize(parts, exact, cfg['n_eval'], cfg['prefix'])
    recovered = {key: bool(np.all(g['selected_indices'] == g['exact_selected_index'])) for key, g in groups.items()}
    result = dict(description='Kernel and BA objective curves of the mean-and-variance example over three '
                              'repetitions, with selections and errors against the exact EIGs.',
                  designs=ANGLES, settings=settings, exact=exact, groups=groups,
                  all_selections_recovered=recovered,
                  max_rmse={metric: max(g['rmse'] for key, g in groups.items() if key.startswith(metric+':'))
                            for metric in METRICS},
                  # Fits whose selected k is the largest value of the grid (tuning not bracketed).
                  kernel_fits_at_grid_end={level: sum(r['kernel']['k_at_grid_end'] for p in parts for r in p['rows']
                                                      if r['level'] == level) for level in cfg['levels']},
                  repetition_seeds=[p['seed'] for p in parts], fit_seconds=[p['seconds'] for p in parts])
    output = output_path(args.output, 'objectives.json', args.quick)
    write_json(output, result, overwrite=args.overwrite)
    for key, g in groups.items():
        print(f'{key:22s} selected {g["selected_indices"].tolist()} (exact {g["exact_selected_index"]}), '
              f'RMSE {g["rmse"]:.5f}')
    print('wrote', output)


if __name__ == '__main__':
    main()
