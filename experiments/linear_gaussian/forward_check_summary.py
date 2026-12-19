"""Summary of the forward-estimator check on the linear-Gaussian example (Section 4.2 and appendix).

Reads the three repetitions written by ``forward_check.py`` and reports, for
each discrepancy (signed, KL), training size (16,384, 65,536) and estimator
(likelihood kernel, BA):

* ``mean_gap``: the mean conditional KL gap E[log p(Y | Z) - log q(Y | Z)],
  averaged over the three angles and three repetitions, with the SE of the
  three repetition means;
* ``rmse`` and ``max_abs_error`` of the estimates against the exact EIG;
* the selected neighbor counts.

It also lists the numbers quoted in the paper: the largest absolute error
at 65,536 training pairs (Section 4.2, "at most 0.0062 nats") and the
largest mean gap at 16,384 and 65,536 training pairs (Section 4.2 and the
appendix, "from 0.0037 to 0.0021 nats").

Usage (from the repository root, after the three repetitions):

    python experiments/linear_gaussian/forward_check_summary.py

writes results/linear_gaussian/forward_check_summary.json. Runtime under a second.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from gooed.io import read_json, repo_root, write_json

METHODS = ('kernel', 'ba')


def summarize(repeats: list[dict]) -> dict:
    rows = [dict(row, repetition=r['repetition']) for r in repeats for row in r['rows']]
    sizes = sorted({row['n_train'] for row in rows})
    table = []
    for metric in ('signed', 'kl'):
        for n in sizes:
            for method in METHODS:
                cell = [row for row in rows if row['metric'] == metric and row['n_train'] == n]
                gaps = np.array([[row[method]['gap']['mean'] for row in cell if row['repetition'] == r['repetition']]
                                 for r in repeats])
                errors = np.array([row[method]['estimate']['mean']-row['reference'] for row in cell])
                entry = dict(metric=metric, n_train=n, method=method, mean_gap=float(np.mean(gaps.mean(axis=1))),
                             between_repetition_se=float(gaps.mean(axis=1).std(ddof=1)/np.sqrt(len(gaps))),
                             max_gap=float(gaps.max()), rmse=float(np.sqrt(np.mean(errors**2))),
                             max_abs_error=float(np.abs(errors).max()))
                if method == 'kernel':
                    entry['selected_k'] = [row['kernel']['selected_k'] for row in cell]
                table.append(entry)

    def largest(n, key):
        best = max((e for e in table if e['n_train'] == n), key=lambda e: e[key])
        return dict(value=best[key], metric=best['metric'], method=best['method'])

    errors = [dict(value=abs(row[method]['estimate']['mean']-row['reference']), method=method,
                   metric=row['metric'], repetition=row['repetition'], angle=row['angle'], n_train=row['n_train'])
              for row in rows for method in METHODS]
    paper = {}
    for n in sizes:
        paper[str(n)] = dict(largest_mean_gap=largest(n, 'mean_gap'),
                             largest_single_gap=largest(n, 'max_gap'),
                             max_abs_error=max((e for e in errors if e['n_train'] == n), key=lambda e: e['value']))
    return dict(scope='3 angles x 3 repetitions; signed and KL discrepancies; exact learning marginal',
                repetitions=[r['repetition'] for r in repeats], seeds=[r['seed'] for r in repeats],
                rows=table, paper_numbers=paper,
                reference_refinement_max=max(abs(row['reference_refinement']) for row in rows),
                settings=repeats[0]['settings'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--input-dir', default=None,
                        help='folder with repeat-<r>.json (default: results/linear_gaussian/forward_check)')
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--output', help='default: results/linear_gaussian/forward_check_summary.json')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    root = repo_root()
    folder = Path(args.input_dir) if args.input_dir else root/'results/linear_gaussian/forward_check'
    repeats = [read_json(folder/f'repeat-{r}.json') for r in range(args.repetitions)]
    summary = summarize(repeats)
    output = Path(args.output) if args.output else root/'results/linear_gaussian/forward_check_summary.json'
    write_json(output, summary, overwrite=args.overwrite)
    print(f'{"metric":7} {"n_train":>7} {"method":7} {"mean gap":>9} {"rep. SE":>8} {"RMSE":>8} {"max |err|":>9}')
    for e in summary['rows']:
        print(f'{e["metric"]:7} {e["n_train"]:7d} {e["method"]:7} {e["mean_gap"]:9.5f} '
              f'{e["between_repetition_se"]:8.5f} {e["rmse"]:8.5f} {e["max_abs_error"]:9.5f}')
    for n, p in summary['paper_numbers'].items():
        print(f'n_train {n}: largest mean gap {p["largest_mean_gap"]["value"]:.5f} '
              f'({p["largest_mean_gap"]["metric"]}, {p["largest_mean_gap"]["method"]}); '
              f'max |estimate - exact| {p["max_abs_error"]["value"]:.5f} '
              f'({p["max_abs_error"]["metric"]}, {p["max_abs_error"]["method"]}, rep {p["max_abs_error"]["repetition"]}, '
              f'angle {p["max_abs_error"]["angle"]:.4f})')
    print(f'wrote {output}')


if __name__ == '__main__':
    sys.exit(main())
