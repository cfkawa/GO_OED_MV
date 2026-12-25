"""Figure "reference-grid optima" (reference-grid-optima.pdf, Section 4.3).

Mean-and-variance example with prior covariance diag(1.21, 1): for each of the
nine Gaussian references (rows: mean 0, 1, 2; columns: SD 0.5, 1, 2), (a) the
learning angle that maximizes the exact KL EIG among the nine candidates and
(b) its EIG gain over xi = 0, the unique parameter and predictive optimum.

Reads results/mean_variance/reference_grid_exact.json
(experiments/mean_variance/reference_grid_exact.py). Run from the repository root:

    python figures/reference_grid_optima.py

writes figures/output/reference-grid-optima.pdf and .png. About 2 s.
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
NAME = 'reference-grid-optima'


def as_pi(degrees: float) -> str:
    """Label an angle given in degrees as a multiple of pi/16."""
    n = int(round(degrees/11.25))
    if n == 0:
        return '0'
    g = np.gcd(n, 16)
    num, den = n//g, 16//g
    top = r'\pi' if num == 1 else rf'{num}\pi'
    return rf'${top}$' if den == 1 else rf'${top}/{den}$'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--results', default=str(ROOT/'results'),
                        help='folder with the result files (default: results/)')
    parser.add_argument('--output-dir', default=str(ROOT/'figures'/'output'),
                        help='folder for the PDF and PNG (default: figures/output/)')
    args = parser.parse_args(argv)
    exact = json.loads((Path(args.results)/'mean_variance'/'reference_grid_exact.json').read_text())
    output = Path(args.output_dir)
    angles_grid = np.asarray(exact['designs'])

    # References are ordered mean-major (means 0, 1, 2; SDs 0.5, 1, 2), filling the 3 x 3 cells row by row.
    angles = np.empty((3, 3))
    gains = np.empty((3, 3))
    for i, ref in enumerate(exact['references']):
        curve = np.array(exact['information'][ref['id']])
        best = int(curve.argmax())
        angles.flat[i] = np.degrees(angles_grid[best])
        gains.flat[i] = curve[best]-curve[0]

    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
                         'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5})
    fig, axes = plt.subplots(1, 2, figsize=(4.7, 2.45), layout='constrained')
    displays = [(angles, '(a) KL-EIG optimal angle', 'viridis', 0, 90, as_pi),
                (gains, r'(b) EIG gain over $\xi=0$ (nats)', 'Blues', 0, float(gains.max()), lambda v: f'{v:.3f}')]
    for ax, (matrix, title, cmap, vmin, vmax, fmt) in zip(axes, displays):
        im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(3), ['0.5', '1', '2'])
        ax.set_yticks(range(3), ['0', '1', '2'])
        ax.set_xlabel('Reference SD')
        ax.set_ylabel('Reference mean')
        ax.set_title(title, pad=6)
        for iy in range(3):
            for ix in range(3):
                # Black text on light cells, white on dark ones.
                c = im.cmap(im.norm(matrix[iy, ix]))
                luminance = .2126*c[0]+.7152*c[1]+.0722*c[2]
                ax.text(ix, iy, fmt(matrix[iy, ix]), ha='center', va='center',
                        color='black' if luminance > .52 else 'white', fontsize=8)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output/f'{NAME}.pdf', metadata={'CreationDate': None})
    fig.savefig(output/f'{NAME}.png', dpi=200)
    plt.close(fig)
    print('optimal angles (degrees)\n', angles, '\ngains (nats)\n', gains.round(4))
    print('wrote', output/f'{NAME}.pdf')


if __name__ == '__main__':
    main()
