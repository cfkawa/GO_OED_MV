"""Every thermal-example number of Section 4.4, the thermal appendix and the conclusion, from the result files.

Collects the values quoted in the paper from results/thermal/ (and, for the
fixed-reference estimates at the large budget, from the estimator-accuracy
runs in results/estimator_accuracy/thermal/), prints them next to the values
stated in the paper, and writes results/thermal/summary.json. Numbers that
need runs that are not present are reported as missing.

Quantities (paper wording in parentheses):
  candidates           nominal cooling times tau_0(L) at the prior locations
                       (9.36, 65.74, 357.64 s) and the range of measurement
                       times (2.3 to 1431 s);
  fixed reference      reference mean F(0.05, 400000) (869.48 degC); exact
                       parameter / discrepancy information at the parameter
                       optimum (1.277 / 0.069) and the validation optimum
                       (1.158 / 0.312); the predictive EIG also selects the
                       validation optimum; the low-EIG design (0.042); the
                       ratio of discrepancy information ("more than four
                       times"); outcomes with more discrepancy information at
                       the validation optimum (96%); kernel-mixture and BA
                       estimates at the validation optimum, large budget
                       (0.306, 0.309), and their selections;
  shifted references   exact gains of the validation optimum over the
                       parameter optimum (0.2425, 0.2777, 0.3232), estimated
                       gains (0.2414 +- 0.0018, 0.2778 +- 0.0019, 0.3242 +- 0.0018;
                       standard errors across repetitions), kernel-mixture
                       RMSEs (at most 0.0050) and selections;
  Version II           F at the prior locations (817.51 degC), mass of the
                       reference-mean grid (99.98%), exact prospective and
                       representative EIGs at the selected design (0.363,
                       0.255) and their maximizers, fitted selections, the
                       largest distance of the 64-scenario estimates from the
                       exact values ("within 0.003"), the training refinement
                       at the validation optimum (0.354 -> 0.366) and the
                       ordering of the three focal designs, BA minus kernel
                       mixture (0.0049);
  quadrature           largest change under grid and reference-mean refinement
                       (less than 1e-4 nats).

Run from the repository root after the other scripts of this folder:
    python experiments/thermal/summary.py
Takes about a second.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from gooed.exact import thermal as tx
from gooed.io import read_json, write_json
from gooed.rng import REPETITION_STRIDE

from thermal_setup import NOMINAL, PARAMETER_OPTIMUM, RESULTS, ROOT, VALIDATION_OPTIMUM, refuse_existing

REPETITIONS = (0, 1, 2)
ESTIMATOR_ACCURACY_SEED = 4518279
SHIFTS = ('0', '20', '50')


def mean_se(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)/np.sqrt(len(v)))


def load_runs(folder: Path):
    paths = [folder/f'repeat-{r}.json' for r in REPETITIONS]
    return [read_json(p) for p in paths] if all(p.exists() for p in paths) else None


def _show(value) -> str:
    if isinstance(value, float):
        return f'{value:.6g}'
    if isinstance(value, list):
        return '[' + ', '.join(_show(v) for v in value) + ']'
    return str(value)


class Table:
    """Collects (name, value, paper value) entries and prints them."""

    def __init__(self):
        self.entries = []

    def add(self, name, value, paper=None, note=None):
        self.entries.append(dict(name=name, value=value, paper=paper, note=note))
        print(f'{name:<72s} {_show(value):>28s}   paper: {paper if paper is not None else "-"}')

    def missing(self, name, needs):
        self.entries.append(dict(name=name, value=None, note=f'missing: needs {needs}'))
        print(f'{name:<72s} {"(missing)":>28s}   needs {needs}')


def candidates_section(table, exact):
    designs = np.asarray(exact['designs'])
    lengths = sorted({float(d[0]) for d in designs})
    tau = {length: tx.nominal_cooling_time(length) for length in lengths}
    table.add('nominal cooling times tau_0 for L = 2, 10, 50 mm (s)', [round(tau[L], 2) for L in lengths],
              '9.36, 65.74, 357.64')
    # Candidates are 1/4, 1 and 4 times tau_0, rounded to 0.01 s.
    expected = [[L, round(f*tau[L], 2)] for L in lengths for f in (0.25, 1.0, 4.0)]
    table.add('candidate times equal round(f tau_0, 2) for f = 1/4, 1, 4', bool(np.array_equal(expected, designs)))
    table.add('range of measurement times (s)', [float(designs[:, 1].min()), float(designs[:, 1].max())],
              '2.3 to 1431')


def fixed_reference_section(table, exact, realized, accuracy):
    s0 = exact['shifts']['0']
    info = s0['information']
    par, val = s0['argmax']['parameter'], s0['argmax']['validation']
    table.add('initial reference mean F(0.05, 400000) (degC)', s0['reference_mean'], '869.48')
    table.add('parameter-EIG argmax (design index)', par, f'{PARAMETER_OPTIMUM} (2 mm, 9.4 s)')
    table.add('validation-EIG argmax', val, f'{VALIDATION_OPTIMUM} (50 mm, 357.6 s)')
    table.add('predictive-EIG argmax', s0['argmax']['predictive'], f'{VALIDATION_OPTIMUM}')
    table.add('parameter optimum: parameter EIG', info['parameter'][par], '1.277')
    table.add('parameter optimum: validation EIG', info['validation'][par], '0.069')
    table.add('validation optimum: parameter EIG', info['parameter'][val], '1.158')
    table.add('validation optimum: validation EIG', info['validation'][val], '0.312')
    table.add('validation EIG of (10 mm, 263 s) (index 5)', info['validation'][5], '0.042')
    table.add('ratio of discrepancy information, validation / parameter optimum',
              info['validation'][val]/info['validation'][par], 'more than four times')
    if realized is None:
        table.missing('outcomes with more discrepancy information at the validation optimum', 'realized_information.py')
    else:
        table.add('low-EIG design of the figure (design index)', realized['design_indices']['low'], '5 (10 mm, 263 s)')
        table.add('outcomes with more discrepancy information at the validation optimum',
                  realized['fraction_more_discrepancy_information_validation_vs_parameter'], '96%')
    if accuracy is None:
        table.missing('kernel mixture / BA at the validation optimum, large budget (mean of 3)',
                      'results/estimator_accuracy/thermal/repeat-*.json')
        return
    cells = {}
    for run in accuracy:
        for row in run['rows']:
            cells.setdefault((row['level'], row['design_index']), []).append(row['forward'])
    large = cells[('large', VALIDATION_OPTIMUM)]
    table.add('kernel mixture at the validation optimum, large budget (mean of 3)',
              float(np.mean([f['kernel_mixture']['estimate']['mean'] for f in large])), '0.306')
    table.add('BA at the validation optimum, large budget (mean of 3)',
              float(np.mean([f['ba']['estimate']['mean'] for f in large])), '0.309')
    picks = []
    for run in accuracy:
        for level in ('small', 'medium', 'large'):
            rows = sorted((r for r in run['rows'] if r['level'] == level), key=lambda r: r['design_index'])
            for method in ('kernel', 'kernel_mixture', 'ba'):
                picks.append(int(np.argmax([r['forward'][method]['estimate']['mean'] for r in rows])))
    table.add('forward estimators selecting the validation optimum (runs)',
              f'{sum(p == VALIDATION_OPTIMUM for p in picks)}/{len(picks)}', 'every repetition and budget')


def shifted_section(table, exact, runs):
    for s in SHIFTS:
        table.add(f'exact gain of the validation over the parameter optimum, shift {s} degC',
                  exact['shifts'][s]['validation_gain_over_parameter_optimum'],
                  {'0': '0.2425 (0.243)', '20': '0.2777 (0.278)', '50': '0.3232 (0.323)'}[s])
        table.add(f'exact validation-EIG argmax, shift {s} degC', exact['shifts'][s]['argmax']['validation'], '7')
    if runs is None:
        table.missing('shifted-reference estimates', 'shifted_references.py (3 repetitions)')
        return
    exact_values = {f'kl_{s}': exact['shifts'][s]['information']['validation'] for s in SHIFTS}
    exact_values['predictive'] = exact['shifts']['0']['information']['predictive']
    rmse = {}
    for name, truth in exact_values.items():
        estimates = np.array([[row['estimates'][name]['kernel_mixture']['mean'] for row in run['rows']]
                              for run in runs])
        rmse[name] = float(np.sqrt(np.mean((estimates-np.asarray(truth))**2)))
        picks = [int(np.argmax(e)) for e in estimates]
        table.add(f'kernel-mixture RMSE, {name}', rmse[name])
        table.add(f'kernel-mixture selections, {name} (exact argmax {int(np.argmax(truth))})', picks)
        if name.startswith('kl_'):
            gains = estimates[:, VALIDATION_OPTIMUM]-estimates[:, PARAMETER_OPTIMUM]
            mean, se = mean_se(gains)
            table.add(f'estimated gain +- SE across repetitions, {name}', [mean, se],
                      {'kl_0': '0.2414 +- 0.0018 (0.241)', 'kl_20': '0.2778 +- 0.0019 (0.278)',
                       'kl_50': '0.3242 +- 0.0018 (0.324)'}[name])
    table.add('largest kernel-mixture RMSE over the four targets', max(rmse.values()), 'at most 0.0050')


def version2_section(table, exact2, runs, refinements, ba_runs):
    U2, Ur = np.array(exact2['information']['version_II']), np.array(exact2['information']['representative'])
    table.add('response at the prior locations F(0.06187, 402250) (degC)', exact2['representative_mean'], '817.51')
    table.add('reference-mean grid 540:10:1160, probability covered', exact2['mean_density_mass_on_grid'], '99.98%')
    table.add('exact prospective EIG argmax', exact2['argmax']['version_II'], '7')
    table.add('exact representative EIG argmax', exact2['argmax']['representative'], '7')
    table.add('exact prospective EIG at the selected design', float(U2[VALIDATION_OPTIMUM]), '0.363')
    table.add('exact representative EIG at the selected design', float(Ur[VALIDATION_OPTIMUM]), '0.255')
    if runs is None:
        table.missing('prospective estimates', 'prospective.py (3 repetitions)')
    else:
        fit2 = np.array([[row['prefix_means']['64'] for row in run['rows']] for run in runs])
        fitr = np.array([[row['representative']['mean'] for row in run['rows']] for run in runs])
        table.add('prospective selections (64 scenarios), per repetition', [int(np.argmax(f)) for f in fit2], '7, 7, 7')
        table.add('representative selections, per repetition', [int(np.argmax(f)) for f in fitr], '7, 7, 7')
        table.add('largest |mean of 3 prospective estimates - exact| over the nine designs',
                  float(np.max(np.abs(fit2.mean(0)-U2))), 'within 0.003')
        table.add('largest |mean of 3 representative estimates - exact| over the nine designs',
                  float(np.max(np.abs(fitr.mean(0)-Ur))))
    if runs is None or refinements is None:
        table.missing('training refinement', 'prospective.py and prospective_refinement.py')
    else:
        counts = (4096, 16384, 65536)
        means = {}
        for di in (PARAMETER_OPTIMUM, NOMINAL, VALIDATION_OPTIMUM):
            values = []
            for run, ref in zip(runs, refinements):
                training = next(row for row in ref['rows'] if row['design_index'] == di)['training']
                by_count = {**{int(n): t['mean'] for n, t in training.items()}, 16384: run['rows'][di]['prefix_means']['64']}
                values.append([by_count[n] for n in counts])
            means[di] = np.mean(values, axis=0)
        table.add('validation optimum, training pairs 4,096 / 16,384 / 65,536 (mean of 3)',
                  means[VALIDATION_OPTIMUM].tolist(), '0.354 -> 0.366')
        ordered = all(means[PARAMETER_OPTIMUM][i] < means[NOMINAL][i] < means[VALIDATION_OPTIMUM][i]
                      for i in range(len(counts)))
        table.add('ordering parameter optimum < nominal < validation optimum at every training count', ordered,
                  'ordering unchanged')
    if ba_runs is None:
        table.missing('BA minus kernel mixture', 'prospective_ba.py (3 repetitions)')
    else:
        differences = [row['ba_minus_kernel_mixture']['mean'] for run in ba_runs for row in run['rows']]
        table.add(f'BA minus kernel mixture, mean over {len(differences)} fits', float(np.mean(differences)), '0.0049')
        table.add('BA minus kernel mixture, range', [float(np.min(differences)), float(np.max(differences))])


def quadrature_section(table, refinement):
    if refinement is None:
        table.missing('quadrature refinement', 'exact_refinement.py')
        return
    if 'grids' in refinement:
        table.add('largest EIG change, grids refined (shifts 0/20/50, representative)',
                  refinement['grids']['max_change_overall'], 'less than 1e-4')
    if 'reference_means' in refinement:
        table.add('largest prospective-EIG change, reference-mean step 5 degC',
                  refinement['reference_means']['max_change'], 'less than 1e-4')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', default=str(RESULTS), help='folder with the thermal results')
    parser.add_argument('--estimator-accuracy', default=str(ROOT/'results'/'estimator_accuracy'/'thermal'),
                        help='folder with the thermal estimator-accuracy runs (repeat-<r>.json)')
    parser.add_argument('--output', help='summary file (default <results>/summary.json)')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    results = Path(args.results)
    output = Path(args.output) if args.output else results/'summary.json'
    refuse_existing([output], args.overwrite)
    started = time.perf_counter()

    def optional(name):
        path = results/name
        return read_json(path) if path.exists() else None

    exact, exact2 = read_json(results/'exact.json'), read_json(results/'exact_version2.json')
    accuracy_paths = [Path(args.estimator_accuracy)/f'repeat-{r}.json' for r in REPETITIONS]
    accuracy = None
    if all(p.exists() for p in accuracy_paths):
        accuracy = [read_json(p) for p in accuracy_paths]
        if any(run.get('status') != 'completed' or run.get('seed') != ESTIMATOR_ACCURACY_SEED+REPETITION_STRIDE*r
               for r, run in zip(REPETITIONS, accuracy)):
            accuracy = None
    table = Table()
    candidates_section(table, exact)
    fixed_reference_section(table, exact, optional('realized_information.json'), accuracy)
    shifted_section(table, exact, load_runs(results/'shifted_references'))
    version2_section(table, exact2, load_runs(results/'prospective'), load_runs(results/'prospective_refinement'),
                     load_runs(results/'prospective_ba'))
    quadrature_section(table, optional('exact_refinement.json'))
    write_json(output, dict(entries=table.entries, seconds=time.perf_counter()-started), overwrite=args.overwrite)
    print(f'wrote {output}')


if __name__ == '__main__':
    main()
