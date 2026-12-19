"""Estimator-accuracy table (Section 4.5), budget table and mean-and-variance
error controls (appendix) from the study runs.

Reads the three repetitions of ``run_study.py`` for the mean-and-variance and
thermal examples (results/estimator_accuracy/<model>/repeat-<r>.json,
r = 0, 1, 2), the evaluation refinement (``evaluation_refinement.py``) and the
exact EIGs (results/mean_variance/exact_kl.json, key information.kl, and
results/thermal/exact.json, key information.validation, written by
experiments/mean_variance/exact_kl.py and experiments/thermal/exact.py), and
computes

* for every estimator and budget: the RMSE against the exact EIG over the nine
  designs and three repetitions, the mean error, the design selected in each
  repetition, how often it is the exact optimum ("Correct") and its loss;
* the learning-model runs per design and repetition at the medium budget
  (forward-simulation estimators: one value; posterior estimator: median and
  range over the 27 cells, since in the thermal example proposals outside the
  positive support skip the likelihood);
* the budget table of the appendix (sample sizes and model-evaluation counts,
  checked against the counts recorded in the runs);
* the share of flagged MCMC outcomes;
* the mean-and-variance controls: KDE RMSEs with exact posterior draws at the
  angle indices 0, 4, 8 (medium budget), and the RMSEs of the large-budget
  kernel and BA fits with 16,384, 65,536 and 131,072 evaluation pairs.

Writes results/estimator_accuracy/summary.json and prints the table.

    python experiments/estimator_accuracy/summarize.py
    python experiments/estimator_accuracy/summarize.py --quick    # the --quick runs that exist

Takes about a second. ``--runs`` (folder with ``<model>/repeat-<r>.json``) and
``--output`` select other folders and files (the same options as
``experiments/ten_parameter/summarize.py``); ``--exact-mean-variance``,
``--exact-thermal`` and ``--refinement`` select other input files. With
``--quick`` the examples, repetitions and evaluation refinement that exist
under work/quick/estimator_accuracy/ are summarized against the paper's exact
values.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from gooed.io import read_json, write_json
from gooed.study import CONTROL_LEVEL, LEVELS, POSTERIOR_LEVELS

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/'results'/'estimator_accuracy'
QUICK_RESULTS = ROOT/'work'/'quick'/'estimator_accuracy'
SEEDS = {'mean_variance': (3518279, 3618282, 3718285), 'thermal': (4518279, 4618282, 4718285)}
EXACT = {'mean_variance': (ROOT/'results/mean_variance/exact_kl.json', 'kl'),
         'thermal': (ROOT/'results/thermal/exact.json', 'validation')}
ESTIMATORS = {'kernel': 'Kernel', 'kernel_mixture': 'Kernel mixture', 'ba': 'BA',
              'mcmc_raw': 'MCMC, KDE of Z', 'mcmc_sqrt': 'MCMC, KDE of sqrt(Z)'}
FORWARD = ('kernel', 'kernel_mixture', 'ba')


def exact_information(path, key: str) -> np.ndarray:
    """Exact EIG per design from an exact-value file (``information[key]``)."""
    information = read_json(path)['information']
    return np.asarray(information[key] if isinstance(information, dict) else information, dtype=float)


def load_runs(folder: Path, seeds, repetitions=(0, 1, 2)) -> list[dict]:
    """Repetitions ``repeat-<r>.json`` (default r = 0, 1, 2), checked against the paper seeds."""
    runs = []
    for r in repetitions:
        seed = seeds[r]
        run = read_json(folder/f'repeat-{r}.json')
        if run['status'] != 'completed' or run['seed'] != seed:
            raise ValueError(f'{folder}/repeat-{r}.json is not a completed run with seed {seed}.')
        runs.append(run)
    return runs


def cell_estimate(row: dict, estimator: str, sampler: str = 'mcmc'):
    if estimator in FORWARD:
        return row['forward'][estimator]['estimate']['mean']
    if 'posterior' not in row or sampler not in row['posterior']:
        return None
    return row['posterior'][sampler][estimator.split('_')[1]]['estimate']


def estimate_table(runs, estimator: str, level: str, n_designs: int, sampler: str = 'mcmc',
                   indices=None) -> np.ndarray | None:
    """Estimates (repetition, design); NaN where a cell has no value."""
    table = np.full((len(runs), n_designs), np.nan)
    for r, run in enumerate(runs):
        for row in run['rows']:
            if row['level'] == level:
                value = cell_estimate(row, estimator, sampler)
                if value is not None:
                    table[r, row['design_index']] = value
    if indices is not None:
        table = table[:, indices]
    return None if np.isnan(table).all() else table


def accuracy(table: np.ndarray, exact: np.ndarray) -> dict:
    error = table-exact
    picks = [int(np.argmax(t)) for t in table]
    best = int(np.argmax(exact))
    return dict(rmse=float(np.sqrt(np.mean(error**2))), mean_error=float(error.mean()),
                max_abs_error=float(np.abs(error).max()), selections=picks,
                correct=sum(p == best for p in picks), selection_loss=[float(exact[best]-exact[p]) for p in picks],
                estimates=table.tolist())


def runs_at_level(runs, level: str) -> dict:
    """Learning- and validation-model runs per design and repetition."""
    rows = [row for run in runs for row in run['rows'] if row['level'] == level]
    forward = {(row['forward']['model_evaluations']['learning'], row['forward']['model_evaluations']['validation'])
               for row in rows}
    if len(forward) != 1:
        raise ValueError('Forward-simulation run counts differ between cells.')
    learning, validation = forward.pop()
    out = dict(forward=dict(learning=learning, validation=validation))
    if level in POSTERIOR_LEVELS:
        mcmc = np.array([row['posterior']['mcmc']['sampler']['model_evaluations']['learning_evaluations']
                         for row in rows])
        density = np.array([row['posterior']['mcmc']['raw']['validation_evaluations'] for row in rows])
        sampler_validation = np.array([row['posterior']['mcmc']['sampler']['model_evaluations']['validation_evaluations']
                                       for row in rows])
        out['posterior'] = dict(
            learning_median=float(np.median(mcmc)), learning_minimum=int(mcmc.min()),
            learning_maximum=int(mcmc.max()), learning_mean=float(mcmc.mean()), cells=len(mcmc),
            # Discrepancy evaluations of one KDE coordinate: prior bank plus all posterior draws.
            validation_density=sorted(set(density.tolist())),
            validation_outcomes=sorted(set(sampler_validation.tolist())))
    return out


def flagged(runs, level: str, sampler: str = 'mcmc') -> dict:
    """Outcomes flagged by the convergence checks (either KDE coordinate; the sets coincide in the paper runs)."""
    counts = dict(raw=0, sqrt=0, union=0, outcomes=0)
    for run in runs:
        for row in run['rows']:
            if row['level'] != level or sampler not in row.get('posterior', {}):
                continue
            p = row['posterior'][sampler]
            raw, sqrt = set(p['raw']['unresolved_outcomes']), set(p['sqrt']['unresolved_outcomes'])
            counts['raw'] += len(raw)
            counts['sqrt'] += len(sqrt)
            counts['union'] += len(raw | sqrt)
            counts['outcomes'] += len(p['raw']['outcome_values'])
    counts['fraction'] = counts['union']/counts['outcomes'] if counts['outcomes'] else None
    return counts


def budgets(runs_by_example: dict) -> dict:
    """Budget table of the appendix from the study settings, checked against the recorded counts."""
    first = next(iter(runs_by_example.values()))[0]['levels']
    table = {}
    for level in LEVELS:
        s = first[level]
        entry = dict(training_pairs=s['n_train'], tuning_pairs=s['n_tune'], evaluation_pairs=s['n_eval'],
                     sobol_points=s['n_marginal'],
                     learning_evaluations=s['n_train']+s['n_tune']+s['n_eval']+s['n_marginal'],
                     validation_evaluations=s['n_train']+s['n_tune']+s['n_eval'])
        if level in POSTERIOR_LEVELS:
            entry.update(learning_outcomes=s['n_outer'], prior_samples=s['n_prior'], warmup=s['warmup'],
                         draws_per_chain=s['draws'], chains=s['chains'], chain_start_bank=s['init_bank'],
                         posterior_samples=s['chains']*s['draws']*s['n_outer'])
        for runs in runs_by_example.values():
            for run in runs:
                if any(run['levels'][level][key] != value for key, value in s.items()):
                    raise ValueError('Budgets differ between runs.')
                counts = runs_at_level([run], level)['forward']
                if (counts['learning'], counts['validation']) != (entry['learning_evaluations'],
                                                                  entry['validation_evaluations']):
                    raise ValueError('Recorded forward run counts disagree with the budgets.')
        table[level] = entry
    return table


def exact_posterior_control(runs, exact: np.ndarray) -> dict:
    """KDE estimator with exact Gaussian posterior draws (medium budget, control angles)."""
    indices = runs[0]['control_indices']
    out = dict(design_indices=indices)
    for coordinate in ('raw', 'sqrt'):
        independent = estimate_table(runs, f'mcmc_{coordinate}', CONTROL_LEVEL, len(exact), 'independent', indices)
        mcmc = estimate_table(runs, f'mcmc_{coordinate}', CONTROL_LEVEL, len(exact), 'mcmc', indices)
        error = independent-exact[indices]
        out[coordinate] = dict(rmse=float(np.sqrt(np.mean(error**2))), mean_error=float(error.mean()),
                               mcmc_rmse_same_cells=float(np.sqrt(np.mean((mcmc-exact[indices])**2))),
                               estimates=independent.tolist())
    out['flagged'] = flagged(runs, CONTROL_LEVEL, 'independent')
    return out


def evaluation_refinement(path: Path, exact: np.ndarray) -> dict:
    data = read_json(path)
    if data['status'] != 'completed':
        raise ValueError(f'{path} is not complete.')
    out = {}
    for method in ('kernel', 'ba'):
        rows = [row for row in data['rows'] if row['method'] == method]
        out[method] = {}
        for i, n in enumerate(data['settings']['sizes']):
            error = np.array([row['prefixes'][i]['mean']-exact[row['design_index']] for row in rows])
            out[method][str(n)] = dict(rmse=float(np.sqrt(np.mean(error**2))), mean_error=float(error.mean()),
                                       cells=len(error))
    out['selected_k'] = sorted({row['selected_k'] for row in data['rows'] if row['method'] == 'kernel'})
    return out


def summarize(exact_paths: dict, refinement: Path | None, runs_folder: Path = RESULTS,
              repetitions: dict | None = None) -> dict:
    """Summary of the study runs in ``runs_folder``/<model>/.

    ``repetitions`` maps each example to the repetitions to read (default:
    both examples, r = 0, 1, 2); ``refinement`` may be None to skip the
    evaluation refinement.
    """
    repetitions = repetitions or {name: (0, 1, 2) for name in SEEDS}
    runs_by_example = {name: load_runs(runs_folder/name, SEEDS[name], reps) for name, reps in repetitions.items()}
    summary = dict(exact_sources={name: dict(file=str(Path(path).resolve().relative_to(ROOT))
                                             if Path(path).resolve().is_relative_to(ROOT) else Path(path).name,
                                             key=key) for name, (path, key) in exact_paths.items()},
                   seeds={name: list(seeds) for name, seeds in SEEDS.items()},
                   budgets=budgets(runs_by_example), examples={})
    for name, runs in runs_by_example.items():
        exact = exact_information(*exact_paths[name])
        example = dict(exact=exact.tolist(), exact_optimum=int(np.argmax(exact)), estimators={})
        for estimator in ESTIMATORS:
            entry = {}
            for level in LEVELS:
                table = estimate_table(runs, estimator, level, len(exact))
                if table is not None:
                    entry[level] = accuracy(table, exact)
            levels = list(entry)
            entry['correct'] = dict(count=sum(entry[level]['correct'] for level in levels),
                                    out_of=len(runs)*len(levels))
            example['estimators'][estimator] = entry
        example['runs'] = {level: runs_at_level(runs, level) for level in LEVELS}
        medium = example['runs']['medium']
        example['posterior_to_forward_learning_runs'] = medium['posterior']['learning_median']/medium['forward']['learning']
        example['flagged'] = {level: flagged(runs, level) for level in POSTERIOR_LEVELS}
        example['selected_k'] = {level: [row['forward']['kernel']['selected_k'] for run in runs for row in run['rows']
                                         if row['level'] == level] for level in LEVELS}
        example['selected_alpha'] = {level: [row['forward']['kernel_mixture']['selected_alpha'] for run in runs
                                             for row in run['rows'] if row['level'] == level] for level in LEVELS}
        if name == 'mean_variance':
            example['exact_posterior_control'] = exact_posterior_control(runs, exact)
            if refinement is not None:
                example['evaluation_refinement'] = evaluation_refinement(refinement, exact)
        summary['examples'][name] = example
    return summary


def print_table(summary: dict):
    print(f'{"Example":18s}{"Estimator":24s}{"Small":>9s}{"Medium":>9s}{"Large":>9s}{"Correct":>9s}{"Runs":>11s}')
    for name, example in summary['examples'].items():
        medium = example['runs']['medium']
        for estimator, label in ESTIMATORS.items():
            entry = example['estimators'][estimator]
            cells = ''.join(f'{entry[level]["rmse"]:9.4f}' if level in entry else ' '*9 for level in LEVELS)
            runs = medium['forward']['learning'] if estimator in FORWARD else medium['posterior']['learning_median']
            print(f'{name:18s}{label:24s}{cells}{entry["correct"]["count"]:>6d}/{entry["correct"]["out_of"]:<2d}'
                  f'{runs:>11,.0f}')
    mv = summary['examples'].get('mean_variance', {})
    if 'exact_posterior_control' in mv:
        control = mv['exact_posterior_control']
        print(f'\nExact-posterior KDE RMSE (angles {control["design_indices"]}): Z {control["raw"]["rmse"]:.4f}, '
              f'sqrt(Z) {control["sqrt"]["rmse"]:.4f}')
    for method, values in mv.get('evaluation_refinement', {}).items():
        if method != 'selected_k':
            print(f'Evaluation refinement, {method}: '
                  + ', '.join(f'{n}: {v["rmse"]:.6f}' for n, v in values.items()))
    for name, example in summary['examples'].items():
        print(f'{name} flagged MCMC outcomes: '
              + ', '.join(f'{level} {f["union"]}/{f["outcomes"]}' for level, f in example['flagged'].items())
              + f'; posterior/forward learning runs at medium: {example["posterior_to_forward_learning_runs"]:.1f}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--runs', type=Path,
                        help='folder with <model>/repeat-<r>.json (default: results/estimator_accuracy, '
                             'or work/quick/estimator_accuracy with --quick)')
    parser.add_argument('--exact-mean-variance', type=Path, default=EXACT['mean_variance'][0])
    parser.add_argument('--exact-thermal', type=Path, default=EXACT['thermal'][0])
    parser.add_argument('--refinement', type=Path,
                        help='evaluation refinement (default: mean_variance/evaluation_refinement.json '
                             'in the runs folder)')
    parser.add_argument('--output', type=Path, help='summary file (default: summary.json in the default runs folder)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true',
                        help='summarize the --quick runs of run_study.py and evaluation_refinement.py that exist')
    args = parser.parse_args(argv)
    default = QUICK_RESULTS if args.quick else RESULTS
    runs = args.runs or default
    refinement = args.refinement or runs/'mean_variance'/'evaluation_refinement.json'
    repetitions = None
    if args.quick:
        repetitions = {name: [r for r in range(3) if (runs/name/f'repeat-{r}.json').exists()] for name in SEEDS}
        repetitions = {name: reps for name, reps in repetitions.items() if reps}
        if not repetitions:
            sys.exit(f'No runs in {runs}; run run_study.py --quick first.')
        if not refinement.exists():
            refinement = None
    exact_paths = {'mean_variance': (args.exact_mean_variance, EXACT['mean_variance'][1]),
                   'thermal': (args.exact_thermal, EXACT['thermal'][1])}
    summary = summarize(exact_paths, refinement, runs, repetitions)
    output = args.output or default/'summary.json'
    write_json(output, summary, overwrite=args.overwrite)
    print_table(summary)
    print(f'wrote {output}')


if __name__ == '__main__':
    main()
