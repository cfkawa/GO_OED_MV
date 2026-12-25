"""Figure "thermal example with prospective references" (thermal-version2.pdf, Section 4.4).

Panels:
  (a) prospective (Version II) and representative-reference EIG of the nine
      candidates: exact (open markers) and kernel-mixture estimates with 64
      reference scenarios (filled markers, mean and one standard error across
      three repetitions); candidates grouped by thickness, with measurement
      times relative to the nominal cooling time tau_0;
  (b) prospective estimates with 8, 16, 32 and 64 reference scenarios at the
      parameter optimum, the nominal design and the validation optimum;
  (c) prospective estimates with 4,096, 16,384 and 65,536 training pairs at
      the same designs (16,384 is the setting of panels a and b).
Dotted lines mark the exact prospective EIGs.

Reads results/thermal/exact_version2.json, results/thermal/prospective/repeat-{0,1,2}.json
and results/thermal/prospective_refinement/repeat-{0,1,2}.json (scripts in
experiments/thermal/); writes figures/output/thermal-version2.pdf and .png.

Run from the repository root:
    python figures/thermal_version2.py
About 2 s.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAME = 'thermal-version2'
REPETITIONS = (0, 1, 2)
FOCAL = {1: ('tab:orange', 'Parameter optimum'), 4: ('tab:green', 'Nominal design'),
         7: ('tab:blue', 'Validation optimum')}


def mean_se(a):
    """Mean and standard error across repetitions (axis 0)."""
    a = np.asarray(a, float)
    return a.mean(0), a.std(0, ddof=1)/np.sqrt(a.shape[0])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--results', default=str(ROOT/'results'),
                        help='folder with the result files (default: results/)')
    parser.add_argument('--output-dir', default=str(ROOT/'figures'/'output'),
                        help='folder for the PDF and PNG (default: figures/output/)')
    args = parser.parse_args(argv)
    results = Path(args.results)/'thermal'
    exact = json.loads((results/'exact_version2.json').read_text())
    U2, Ur = np.array(exact['information']['version_II']), np.array(exact['information']['representative'])
    designs = exact['designs']
    runs = [json.loads((results/'prospective'/f'repeat-{r}.json').read_text()) for r in REPETITIONS]
    refinements = [json.loads((results/'prospective_refinement'/f'repeat-{r}.json').read_text()) for r in REPETITIONS]

    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
                         'legend.fontsize': 6.6, 'xtick.labelsize': 6.8, 'ytick.labelsize': 7})
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6), constrained_layout=True)

    ax = axs[0]
    x = np.arange(len(designs))
    fit2, se2 = mean_se([[row['prefix_means']['64'] for row in run['rows']] for run in runs])
    fitr, ser = mean_se([[row['representative']['mean'] for row in run['rows']] for run in runs])
    ax.plot(x, U2, 'o', mfc='none', mec='k', ms=6, label='Prospective, exact')
    ax.errorbar(x, fit2, yerr=se2, fmt='o', color='tab:blue', ms=3, capsize=2, label='Prospective, kernel mixture')
    ax.plot(x, Ur, 's', mfc='none', mec='0.45', ms=5.5, label='Representative, exact')
    ax.errorbar(x, fitr, yerr=ser, fmt='s', color='0.45', ms=2.6, capsize=2, label='Representative, kernel mixture')
    ax.set_xticks(x, [r'$\frac{1}{4}\tau_0$', r'$\tau_0$', r'$4\tau_0$']*3, fontsize=6.4)
    for g, length in enumerate(sorted({d[0] for d in designs})):
        ax.text(3*g+1, -0.2, f'{length*1000:g} mm', transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=6.8)
        if g:
            ax.axvline(3*g-0.5, color='0.9', lw=0.6, zorder=0)
    ax.set_ylabel('Expected information gain (nats)')
    ax.set_title('(a) EIG of the nine candidates')
    ax.legend(frameon=False, loc='upper left', fontsize=6.0)
    ax.set_ylim(0, max(U2.max(), fit2.max())*1.6)

    ax = axs[1]
    prefixes = [8, 16, 32, 64]
    for di, (color, name) in FOCAL.items():
        length, time = designs[di]
        m, s = mean_se([[run['rows'][di]['prefix_means'][str(p)] for p in prefixes] for run in runs])
        ax.errorbar(prefixes, m, yerr=s, color=color, marker='o', ms=3, capsize=2, lw=1.1,
                    label=f'{name} ({length*1000:g} mm, {time:.1f} s)')
        ax.axhline(U2[di], color=color, ls=':', lw=0.9)
    ax.set_xscale('log', base=2)
    ax.set_xticks(prefixes, [str(p) for p in prefixes])
    ax.set_xlabel('Reference scenarios')
    ax.set_ylabel('Prospective EIG (nats)')
    ax.set_title('(b) Scenario refinement')
    ax.legend(frameon=False, loc='center left', bbox_to_anchor=(0.02, 0.40), fontsize=5.8)

    ax = axs[2]
    counts = [4096, 16384, 65536]
    for di, (color, _) in FOCAL.items():
        values = []
        for run, refinement in zip(runs, refinements):
            training = next(row for row in refinement['rows'] if row['design_index'] == di)['training']
            # 16,384 training pairs is the setting of prospective.py (64 scenarios).
            by_count = {**{int(n): t['mean'] for n, t in training.items()}, 16384: run['rows'][di]['prefix_means']['64']}
            values.append([by_count[n] for n in counts])
        m, s = mean_se(values)
        ax.errorbar(counts, m, yerr=s, color=color, marker='o', ms=3, capsize=2, lw=1.1)
        ax.axhline(U2[di], color=color, ls=':', lw=0.9)
    ax.set_xscale('log', base=2)
    ax.set_xticks(counts, ['4,096', '16,384', '65,536'])
    ax.set_xlabel('Training pairs')
    ax.set_ylabel('Prospective EIG (nats)')
    ax.set_title('(c) Training refinement')
    ax.text(0.97, 0.40, 'dotted lines: exact', transform=ax.transAxes, ha='right', va='bottom',
            fontsize=6.4, color='0.35')

    for a in axs:
        a.spines[['top', 'right']].set_visible(False)
    output = Path(args.output_dir)/f'{NAME}.pdf'
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={'CreationDate': None})
    fig.savefig(output.with_suffix('.png'), dpi=200)
    print(f'wrote {output} and {output.with_suffix(".png").name}')


if __name__ == '__main__':
    main()
