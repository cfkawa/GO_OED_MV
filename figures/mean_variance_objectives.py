"""Figure "mean-and-variance objectives" (mean-variance-objectives.pdf, Section 4.3).

Three panels (KL, area and Kolmogorov discrepancies) of the estimated EIG over
the learning angle: BA and likelihood-kernel curves with 16,384 (dotted) and
65,536 (solid) training pairs, each the mean of three repetitions, shading of
one standard error across repetitions at 65,536, dots at the maximizers of the
mean curves, and the exact EIGs (dashed; quadrature for KL, Monte Carlo for
area and Kolmogorov).

Reads results/mean_variance/objectives.json, exact_kl.json and
exact_area_ks.json (experiments/mean_variance/objectives.py, exact_kl.py,
exact_area_ks.py). Run from the repository root:

    python figures/mean_variance_objectives.py

writes figures/output/mean-variance-objectives.pdf and .png. About 2 s.
"""
#%%
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAME = 'mean-variance-objectives'
METRICS = ('kl', 'area', 'ks')
TITLES = {'kl': 'KL discrepancy', 'area': 'Area discrepancy', 'ks': 'Kolmogorov discrepancy'}
COLORS = {'ba': '#00679a', 'kernel': '#d17618'}
print('running')

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--results', default=str(ROOT/'results'),
                        help='folder with the result files (default: results/)')
    parser.add_argument('--output-dir', default=str(ROOT/'figures'/'output'),
                        help='folder for the PDF and PNG (default: figures/output/)')
    args = parser.parse_args(argv)
    results, output = Path(args.results)/'mean_variance', Path(args.output_dir)
    objectives = json.loads((results/'objectives.json').read_text())
    exact = dict(kl=json.loads((results/'exact_kl.json').read_text())['information']['kl'])
    exact.update({m: v for m, v in json.loads((results/'exact_area_ks.json').read_text())['information'].items()
                  if m in ('area', 'ks')})
    angles = np.asarray(objectives['designs'])

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.labelsize': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 7.4})
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), sharex=True)
    for ax, metric in zip(axs, METRICS):
        for method in ('ba', 'kernel'):
            for level in ('medium', 'large'):
                group = objectives['groups'][f'{metric}:{level}:{method}']
                y = np.array(group['mean_curve'])
                label = f'{"BA" if method == "ba" else "Kernel"}, {"16k" if level == "medium" else "65k"}'
                ax.plot(angles, y, ':' if level == 'medium' else '-', color=COLORS[method],
                        alpha=.6 if level == 'medium' else 1, lw=1.3, label=label)
                if level == 'large':
                    se = np.array(group['standard_error'])
                    ax.fill_between(angles, y-se, y+se, color=COLORS[method], alpha=.12)
                    chosen = group['mean_selected_index']
                    ax.plot(angles[chosen], y[chosen], 'o', color=COLORS[method], ms=4)
        ax.plot(angles, exact[metric], 'k--', lw=1, label='Exact')
        ax.set(title=TITLES[metric], xlabel='Learning angle (radians)')
        ax.set_xticks([0, np.pi/4, np.pi/2], ['0', r'$\pi/4$', r'$\pi/2$'])
        ax.set_xlim(0, np.pi/2)
        ax.grid(False, which='both', axis='both')
    axs[0].set_ylabel('Expected information gain (nats)')
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, 0.), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .12, 1, 1))
    output.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(output/f'{NAME}.{ext}', bbox_inches='tight', dpi=220,
                    metadata={'CreationDate': None} if ext == 'pdf' else None)
    plt.close(fig)
    print('wrote', output/f'{NAME}.pdf')


if __name__ == '__main__':
    main()

# %%
