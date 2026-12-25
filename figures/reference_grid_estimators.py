"""Figure "reference-grid estimators" (reference-grid-estimators.pdf, appendix).

One panel per Gaussian reference of the mean-and-variance reference grid:
the exact KL EIG over the learning angle (black) and the likelihood-kernel
(blue) and BA (orange) estimates with 4,096 (dotted) and 16,384 (solid)
training pairs, each the mean of three repetitions; shading spans one standard
error across repetitions at 16,384; the dashed vertical line marks xi = 0, the
parameter and predictive optimum. The x axis is in degrees, as in the paper.

Reads results/mean_variance/reference_grid_estimates.json and
reference_grid_exact.json (experiments/mean_variance/reference_grid_fit.py and
reference_grid_exact.py). Run from the repository root:

    python figures/reference_grid_estimators.py

writes figures/output/reference-grid-estimators.pdf and .png. About 3 s.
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
NAME = 'reference-grid-estimators'
STYLE = [('kernel', '#2878B5'), ('ba', '#D95319')]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--results', default=str(ROOT/'results'),
                        help='folder with the result files (default: results/)')
    parser.add_argument('--output-dir', default=str(ROOT/'figures'/'output'),
                        help='folder for the PDF and PNG (default: figures/output/)')
    args = parser.parse_args(argv)
    results, output = Path(args.results)/'mean_variance', Path(args.output_dir)
    exact = json.loads((results/'reference_grid_exact.json').read_text())
    estimates = json.loads((results/'reference_grid_estimates.json').read_text())
    degrees = np.degrees(np.asarray(exact['designs']))
    curves = {(c['reference'], c['method'], c['n_train']): c for c in estimates['curves']}
    # Smaller training count dotted, larger solid and shaded (4,096 and 16,384 in the paper).
    budgets = list(zip(sorted(estimates['settings']['levels']), (':', '-')))
    largest = budgets[-1][0]

    plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axs = plt.subplots(3, 3, figsize=(6.8, 6.5), sharex=True, layout='constrained')
    for i, ref in enumerate(exact['references']):
        ax = axs.flat[i]
        ax.plot(degrees, exact['information'][ref['id']], color='black', label='Exact', lw=1.3)
        for method, color in STYLE:
            for n, ls in budgets:
                c = curves[ref['id'], method, n]
                mean = np.array(c['mean'])
                label = ('Likelihood kernel' if method == 'kernel' else 'BA')+f', N={n:,}'
                ax.plot(degrees, mean, color=color, ls=ls, label=label, lw=1.1)
                if n == largest:
                    se = np.array(c['standard_error'])
                    ax.fill_between(degrees, mean-se, mean+se, color=color, alpha=.15)
        ax.axvline(0, color='.5', ls='--', lw=.8)
        ax.set_title(f'Mean {ref["mean"]:g}, SD {ref["sd"]:g}')
        ax.set_xticks([0, 45, 90])
        if i % 3 == 0:
            ax.set_ylabel('Information (nats)')
        if i >= 6:
            ax.set_xlabel('Learning angle (degrees)')
    handles, labels = axs.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=2, fontsize=8)
    output.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(output/f'{NAME}.{ext}', dpi=200, bbox_inches='tight',
                    metadata={'CreationDate': None} if ext == 'pdf' else None)
    plt.close(fig)
    print('wrote', output/f'{NAME}.pdf')


if __name__ == '__main__':
    main()
