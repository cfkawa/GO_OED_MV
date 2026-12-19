"""Numbers of the ten-parameter example (Section 4.5 and the appendix on the
ten-parameter model) from the three study repetitions.

Reads results/ten_parameter/repeat-{0,1,2}.json (seeds 3518279, 3618282,
3718285), written by

    python experiments/estimator_accuracy/run_study.py --model ten_dimensional --repetition r

and computes, with standard errors across the three repetitions (SD / sqrt 3
of the repetition values; averages over the ten candidates are taken within
each repetition first):

* the candidate selected in each repetition by every estimator and budget,
  including the kernel and kernel mixture with the wider neighbor grid;
* the large-budget BA estimate and the wider-grid kernel and kernel-mixture
  estimates at the selected candidate;
* the paired kernel-minus-BA difference with the initial grid (k <= 512) and
  with the wider grid (k <= 8192), the kernel-mixture-minus-BA difference and
  the change of the kernel estimate between the grids;
* the selected neighbor counts of both grids and the fits that tried the
  endpoint extension (16,384 and 32,768 neighbors);
* the share of flagged MCMC outcomes, and the change of the posterior Monte
  Carlo estimates when MCMC is replaced by independent rejection draws at
  designs 0 and 9 (medium budget).

Writes results/ten_parameter/summary.json and prints the numbers quoted in
the paper. Takes about a second.

    python experiments/ten_parameter/summarize.py
    python experiments/ten_parameter/summarize.py --quick    # the --quick runs of run_study.py that exist

``--runs`` and ``--output`` select other folders and files (the same options
as ``experiments/estimator_accuracy/summarize.py``).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from gooed.io import read_json, write_json
from gooed.study import CONTROL_LEVEL, LEVELS, POSTERIOR_LEVELS

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/'results'/'ten_parameter'
QUICK_RESULTS = ROOT/'work'/'quick'/'ten_parameter'
SEEDS = (3518279, 3618282, 3718285)


def across(values) -> dict:
    """Mean and standard error across repetitions (SE None for a single repetition)."""
    v = np.asarray(values, dtype=float)
    se = float(v.std(ddof=1)/np.sqrt(len(v))) if len(v) > 1 else None
    return dict(mean=float(v.mean()), se=se, values=v.tolist())


def load_runs(folder: Path, repetitions=(0, 1, 2)) -> list[dict]:
    """Repetitions ``repeat-<r>.json`` (default r = 0, 1, 2), checked against the paper seeds."""
    runs = []
    for r in repetitions:
        seed = SEEDS[r]
        run = read_json(folder/f'repeat-{r}.json')
        if run['status'] != 'completed' or run['seed'] != seed:
            raise ValueError(f'{folder}/repeat-{r}.json is not a completed run with seed {seed}.')
        runs.append(run)
    return runs


def cells(run: dict, level: str) -> dict:
    return {row['design_index']: row for row in run['rows'] if row['level'] == level}


ESTIMATES = {
    'kernel': lambda row: row['forward']['kernel']['estimate']['mean'],
    'kernel_mixture': lambda row: row['forward']['kernel_mixture']['estimate']['mean'],
    'ba': lambda row: row['forward']['ba']['estimate']['mean'],
    'wide_kernel': lambda row: row['wide']['kernel']['estimate']['mean'] if 'wide' in row else None,
    'wide_kernel_mixture': lambda row: row['wide']['kernel_mixture']['estimate']['mean'] if 'wide' in row else None,
    'mcmc_raw': lambda row: row['posterior']['mcmc']['raw']['estimate'] if 'posterior' in row else None,
    'mcmc_sqrt': lambda row: row['posterior']['mcmc']['sqrt']['estimate'] if 'posterior' in row else None,
}


def summarize(folder: Path, repetitions=(0, 1, 2)) -> dict:
    runs = load_runs(folder, repetitions)
    n_designs = len(runs[0]['designs'])
    out = dict(seeds=list(SEEDS), n_designs=n_designs, selections={}, estimates={})
    for name, value in ESTIMATES.items():
        out['selections'][name], out['estimates'][name] = {}, {}
        for level in LEVELS:
            table = [[value(cells(run, level)[j]) for j in range(n_designs)] for run in runs]
            if any(v is None for t in table for v in t):
                continue
            table = np.asarray(table)
            out['selections'][name][level] = [int(np.argmax(t)) for t in table]
            out['estimates'][name][level] = [across(table[:, j]) for j in range(n_designs)]
    # The candidate selected by the forward-simulation estimators (most frequent pick if they disagree).
    forward = Counter(p for name, levels in out['selections'].items() if not name.startswith('mcmc')
                      for picks in levels.values() for p in picks)
    out['common_selection'] = dict(candidate=forward.most_common(1)[0][0], all_forward_agree=len(forward) == 1,
                                   posterior_medium={n: out['selections'][n]['medium'] for n in ('mcmc_raw', 'mcmc_sqrt')})
    best = out['common_selection']['candidate']
    out['at_selected_candidate'] = {name: out['estimates'][name]['large'][best]
                                    for name in ('ba', 'kernel', 'kernel_mixture', 'wide_kernel', 'wide_kernel_mixture')}

    # Paired differences on the same evaluation pairs, averaged over the
    # candidates within each repetition, then across repetitions.
    paired = {}
    for key in ('initial_kernel_minus_ba', 'kernel_minus_ba', 'kernel_mixture_minus_ba', 'kernel_change',
                'kernel_mixture_change'):
        paired[key] = across([np.mean([row['wide']['paired'][key]['mean'] for row in cells(run, 'large').values()])
                              for run in runs])
    out['paired_large'] = paired

    wide_rows = [row for run in runs for row in cells(run, 'large').values()]
    out['neighbors'] = dict(
        initial_grid_selected_k={level: dict(Counter(row['forward']['kernel']['selected_k'] for run in runs
                                                     for row in cells(run, level).values())) for level in LEVELS},
        wide_grid=wide_rows[0]['wide']['k_grid'] + wide_rows[0]['wide']['endpoint_extension'],
        wide_selected_k=dict(sorted(Counter(row['wide']['kernel']['selected_k'] for row in wide_rows).items())),
        endpoint_cases=[dict(seed=run['seed'], design_index=row['design_index'],
                             tried=[t['k'] for t in row['wide']['kernel']['k_trials']],
                             selected_k=row['wide']['kernel']['selected_k'])
                        for run in runs for row in cells(run, 'large').values()
                        if row['wide']['kernel']['endpoint_extension_tried']],
        wide_selected_alpha=dict(Counter(row['wide']['kernel_mixture']['selected_alpha'] for row in wide_rows)))

    flags = {}
    for level in POSTERIOR_LEVELS:
        count = total = 0
        rhat, ess, runs_level = [], [], []
        for run in runs:
            for row in cells(run, level).values():
                p = row['posterior']['mcmc']
                count += len(set(p['raw']['unresolved_outcomes']) | set(p['sqrt']['unresolved_outcomes']))
                total += len(p['raw']['outcome_values'])
                rhat.append(p['sampler']['max_rhat'])
                ess.append(p['sampler']['min_ess_bulk'])
                runs_level.append(p['sampler']['model_evaluations']['learning_evaluations'])
        flags[level] = dict(flagged=count, outcomes=total, fraction=count/total,
                            cell_max_rhat_range=[min(rhat), max(rhat)], cell_min_ess_range=[min(ess), max(ess)],
                            learning_runs_per_cell=sorted(set(runs_level)))
    out['mcmc'] = flags

    controls = {}
    for j in runs[0]['control_indices']:
        entry = {}
        for coordinate in ('raw', 'sqrt'):
            shifts, independent_flagged = [], []
            for run in runs:
                p = cells(run, CONTROL_LEVEL)[j]['posterior']
                if 'independent' not in p:
                    raise ValueError(f'Seed {run["seed"]}, design {j}: no independent-draw control '
                                     f'({p.get("independent_failure", {}).get("error")}).')
                diff = np.asarray(p['independent'][coordinate]['outcome_values'])-p['mcmc'][coordinate]['outcome_values']
                shifts.append(diff.mean())
                independent_flagged.append(len(p['independent'][coordinate]['unresolved_outcomes']))
            entry[coordinate] = dict(independent_minus_mcmc=across(shifts),
                                     independent_flagged=independent_flagged)
        entry['rejection_learning_runs'] = [cells(run, CONTROL_LEVEL)[j]['posterior']['independent']['sampler']
                                            ['model_evaluations']['learning_evaluations'] for run in runs]
        controls[str(j)] = entry
    out['sampler_control'] = controls
    return out


def _pm(v: dict, digits: int) -> str:
    """'mean +- SE' (only the mean for a single repetition)."""
    return f'{v["mean"]:.{digits}f}' + (f' +- {v["se"]:.{digits}f}' if v['se'] is not None else '')


def report(s: dict):
    best = s['common_selection']['candidate']
    print(f'Selected candidate: {best}; all forward estimators agree: {s["common_selection"]["all_forward_agree"]}')
    for name, levels in s['selections'].items():
        print(f'  {name:22s} ' + '  '.join(f'{level}: {p}' for level, p in levels.items()))
    for name, v in s['at_selected_candidate'].items():
        print(f'Large budget, candidate {best}, {name}: {_pm(v, 4)}')
    for key, v in s['paired_large'].items():
        print(f'Paired {key}: {_pm(v, 5)}')
    n = s['neighbors']
    print(f'Initial-grid selected k: {n["initial_grid_selected_k"]}')
    print(f'Wider-grid selected k: {n["wide_selected_k"]}; endpoint cases: {n["endpoint_cases"]}')
    for level, f in s['mcmc'].items():
        print(f'MCMC {level}: flagged {f["flagged"]}/{f["outcomes"]}, max R-hat {f["cell_max_rhat_range"]}, '
              f'min ESS {f["cell_min_ess_range"]}, learning runs {f["learning_runs_per_cell"]}')
    for j, c in s['sampler_control'].items():
        print(f'Design {j}: independent - MCMC, Z {c["raw"]["independent_minus_mcmc"]["mean"]:.4f}, '
              f'sqrt(Z) {_pm(c["sqrt"]["independent_minus_mcmc"], 5)}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--runs', type=Path,
                        help='folder with the repeat-<r>.json runs (default: results/ten_parameter, '
                             'or work/quick/ten_parameter with --quick)')
    parser.add_argument('--output', type=Path, help='summary file (default: summary.json in the default runs folder)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true',
                        help='summarize the --quick runs of run_study.py (the repetitions that exist)')
    args = parser.parse_args(argv)
    default = QUICK_RESULTS if args.quick else RESULTS
    runs = args.runs or default
    repetitions = (0, 1, 2)
    if args.quick:
        repetitions = [r for r in range(3) if (runs/f'repeat-{r}.json').exists()]
        if not repetitions:
            sys.exit(f'No runs in {runs}; run run_study.py --model ten_dimensional --quick first.')
    summary = summarize(runs, repetitions)
    output = args.output or default/'summary.json'
    write_json(output, summary, overwrite=args.overwrite)
    report(summary)
    print(f'wrote {output}')


if __name__ == '__main__':
    main()
