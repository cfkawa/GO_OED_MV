"""Summary of the replicated linear-Gaussian example (Section 4.5, vector learning observations).

Reads the per-job results of ``run.py`` (results/replicated_linear_gaussian/
estimators/) and ``run_full_covariance.py`` (.../full_covariance/) and
computes, for each input (vector or mean), number of replicates m and
discrepancy, over the nine angles and three repetitions:

* the RMSE, bias and largest absolute error of the kernel, kernel-mixture,
  BA and (vector input, m >= 4) full-covariance BA estimates against the
  exact EIG;
* the mean and largest conditional KL gap, and how often each estimator
  selects the exact optimum among the nine angles;
* the error of the Sobol marginal and of the exact-density Monte Carlo
  estimate (a check of the evaluation sample).

The table ``larger_rmse`` holds, for each m and method, the larger of the
signed and KL RMSEs, as reported in the paper, and ``paper_numbers``
collects every number quoted in Section 4.5. At m = 1 the mean input equals
the vector input and the vector jobs are used for both.

Usage (from the repository root, after all jobs):

    python experiments/replicated_linear_gaussian/summarize.py

writes results/replicated_linear_gaussian/summary.json and prints the table.
Runtime about a second.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from gooed.io import read_json, repo_root, write_json

from replicated_setup import ANGLES, METRICS, REPLICATES, REPETITIONS

METHODS = ('kernel', 'kernel_mixture', 'ba')
FULL = 'full_covariance_ba'


def load(folder: Path):
    """Rows keyed by (input, m, metric) with the full-covariance BA estimates merged into the vector rows."""
    groups = defaultdict(list)
    jobs = {}
    for path in sorted((folder/'estimators').glob('r*-m*-*.json')):
        data = read_json(path)
        jobs[path.name] = data
        for row in data['rows']:
            groups[(data['input'], data['m'], row['metric'])].append(dict(row, rep=data['rep']))
    full = {}
    for path in sorted((folder/'full_covariance').glob('r*-m*-a*-*.json')):
        data = read_json(path)
        full[(data['rep'], data['m'], data['metric'], data['angle_index'])] = data
    for (input_kind, m, metric), rows in groups.items():
        if input_kind != 'vector':
            continue
        for row in rows:
            fit = full.get((row['rep'], m, metric, ANGLES.index(row['angle'])))
            if fit is not None:
                if fit['exact'] != row['exact']:
                    raise ValueError('Exact EIGs of the full-covariance fit and the job differ.')
                row[FULL] = fit[FULL]
    return groups, jobs, full


def group_summary(rows: list[dict]) -> dict:
    exact_by_angle = {}
    for row in rows:
        exact_by_angle.setdefault(row['angle'], row['exact'])
    best = max(exact_by_angle, key=exact_by_angle.get)
    reps = sorted({row['rep'] for row in rows})
    entry = dict(n_rows=len(rows), repetitions=reps, exact_by_angle={repr(a): v for a, v in exact_by_angle.items()},
                 exact_optimum=best)
    exact = np.array([row['exact'] for row in rows])
    methods = [m for m in (*METHODS, FULL) if all(m in row for row in rows)]
    for method in methods:
        estimate = np.array([row[method]['estimate']['mean'] for row in rows])
        gap = np.array([row[method]['gap']['mean'] for row in rows])
        error = estimate-exact
        correct, losses = 0, []
        for rep in reps:
            rep_rows = [row for row in rows if row['rep'] == rep]
            # Ties keep the first angle.
            pick = max(rep_rows, key=lambda row: row[method]['estimate']['mean'])['angle']
            correct += pick == best
            losses.append(exact_by_angle[best]-exact_by_angle[pick])
        entry[method] = dict(rmse=float(np.sqrt(np.mean(error**2))), bias=float(error.mean()),
                             max_abs_error=float(np.abs(error).max()), mean_gap=float(gap.mean()),
                             max_gap=float(gap.max()), correct=int(correct), n_reps=len(reps),
                             mean_selection_loss=float(np.mean(losses)))
        if method == 'kernel':
            entry[method]['selected_k'] = sorted({row['kernel']['selected_k'] for row in rows})
        if method == 'kernel_mixture':
            entry[method]['selected_alpha'] = sorted({row['kernel_mixture']['selected_alpha'] for row in rows})
    marginal = np.array([row['marginal_error']['mean'] for row in rows])
    mc = np.array([row['exact_density_mc']['mean'] for row in rows])-exact
    entry.update(marginal_error_mean=float(marginal.mean()), marginal_error_max_abs=float(np.abs(marginal).max()),
                 exact_density_mc_rmse=float(np.sqrt(np.mean(mc**2))))
    return entry


# Jobs of the paper: the mean input was not run at m = 1, and full covariances need m >= 2.
EXPECTED_JOBS = [f'r{rep}-m{m}-{i}.json' for rep in range(REPETITIONS) for m in REPLICATES
                 for i in ('vector', 'mean') if not (i == 'mean' and m == 1)]
EXPECTED_FITS = [(rep, m, metric, a) for rep in range(REPETITIONS) for m in REPLICATES[1:]
                 for metric in METRICS for a in range(len(ANGLES))]


def summarize(folder: Path) -> dict:
    groups, jobs, full = load(folder)
    missing = [name for name in EXPECTED_JOBS if name not in jobs]
    missing += [f'full_covariance/r{rep}-m{m}-a{a}-{metric}.json' for rep, m, metric, a in EXPECTED_FITS
                if (rep, m, metric, a) not in full]
    if missing:
        raise SystemExit(f'{len(missing)} result files are missing, e.g. {missing[:3]}')
    summary = {}
    for input_kind in ('vector', 'mean'):
        for m in REPLICATES:
            for metric in METRICS:
                # At m = 1 the two inputs coincide; the vector jobs serve for both.
                source = 'vector' if m == 1 else input_kind
                rows = groups.get((source, m, metric))
                if rows:
                    summary[f'{input_kind}/{m}/{metric}'] = dict(group_summary(rows), job_input=source)

    def larger(input_kind, m, method):
        values = [summary[f'{input_kind}/{m}/{metric}'][method]['rmse'] for metric in METRICS
                  if f'{input_kind}/{m}/{metric}' in summary and method in summary[f'{input_kind}/{m}/{metric}']]
        return max(values) if len(values) == len(METRICS) else None

    columns = dict(kernel_vector=('vector', 'kernel'), kernel_mean=('mean', 'kernel'),
                   kernel_mixture_vector=('vector', 'kernel_mixture'), kernel_mixture_mean=('mean', 'kernel_mixture'),
                   ba_mean=('mean', 'ba'), ba_vector=('vector', 'ba'), full_covariance_ba_vector=('vector', FULL))
    table = {str(m): {name: larger(i, m, method) for name, (i, method) in columns.items()} for m in REPLICATES}

    # Kernel estimates for the two inputs agree to round-off (the likelihood
    # ratio does not depend on theta, so it cancels between q and r).
    kernel_difference = 0.
    for (input_kind, m, metric), rows in groups.items():
        if input_kind == 'mean':
            other = {(r['rep'], r['angle']): r for r in groups[('vector', m, metric)]}
            for row in rows:
                kernel_difference = max(kernel_difference, abs(row['kernel']['estimate']['mean']
                                                               - other[(row['rep'], row['angle'])]['kernel']['estimate']['mean']))

    def best_two_gap(m, metric):
        values = sorted(summary[f'vector/{m}/{metric}']['exact_by_angle'].values())
        return values[-1]-values[-2]

    selection = {key: {method: f'{entry[method]["correct"]}/{entry[method]["n_reps"]}'
                       for method in (*METHODS, FULL) if method in entry}
                 for key, entry in summary.items()}
    all_correct = all(entry[method]['correct'] == entry[method]['n_reps'] == REPETITIONS
                      for entry in summary.values() for method in (*METHODS, FULL) if method in entry)
    t = table
    paper = dict(
        kernel_n1=t['1']['kernel_vector'], kernel_n64=t['64']['kernel_vector'],
        kernel_mixture_n64=t['64']['kernel_mixture_vector'],
        ba_mean_max_over_n=max(t[str(m)]['ba_mean'] for m in REPLICATES),
        ba_vector_n16=t['16']['ba_vector'], ba_vector_n64=t['64']['ba_vector'],
        full_covariance_ba_n16=t['16']['full_covariance_ba_vector'],
        full_covariance_ba_n64=t['64']['full_covariance_ba_vector'],
        kernel_n16=t['16']['kernel_vector'],
        full_covariance_over_kernel_n16=t['16']['full_covariance_ba_vector']/t['16']['kernel_vector'],
        full_covariance_over_kernel_n64=t['64']['full_covariance_ba_vector']/t['64']['kernel_vector'],
        kernel_mixture_over_kernel_n64=t['64']['kernel_mixture_vector']/t['64']['kernel_vector'],
        every_estimator_selects_optimum_in_every_repetition=all_correct,
        kernel_vector_minus_mean_max_abs=kernel_difference,
        exact_gap_two_best_designs={str(m): {metric: best_two_gap(m, metric) for metric in METRICS}
                                    for m in (1, 64)})
    return dict(groups=summary, larger_rmse=table, selection=selection, paper_numbers=paper,
                jobs=dict(estimators=len(jobs), full_covariance_fits=len(full)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--input-dir', help='folder with estimators/ and full_covariance/ '
                                            '(default: results/replicated_linear_gaussian)')
    parser.add_argument('--output', help='default: results/replicated_linear_gaussian/summary.json')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    root = repo_root()
    folder = Path(args.input_dir) if args.input_dir else root/'results/replicated_linear_gaussian'
    summary = summarize(folder)
    output = Path(args.output) if args.output else folder/'summary.json'
    write_json(output, summary, overwrite=args.overwrite)
    print('Larger of the signed and KL RMSEs (nats); columns: kernel and kernel mixture (vector, mean input),')
    print('BA (mean, vector input), full-covariance BA (vector input)')
    print(f'{"m":>3} ' + ' '.join(f'{n:>9}' for n in ('kern vec', 'kern mean', 'mix vec', 'mix mean',
                                                       'BA mean', 'BA vec', 'BA full')))
    for m, row in summary['larger_rmse'].items():
        print(f'{m:>3} ' + ' '.join(f'{v:9.5f}' if v is not None else f'{"-":>9}' for v in row.values()))
    for key, value in summary['paper_numbers'].items():
        print(f'{key}: {value}')
    print(f'wrote {output}')


if __name__ == '__main__':
    sys.exit(main())
