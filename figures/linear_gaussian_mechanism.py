"""Figure "Linear-Gaussian example" (linear-gaussian-mechanism.pdf, Section 4.2).

Three panels: (a) exact EIG of the parameters and of the signed and KL
discrepancies over the learning angle, with the nine candidate angles (dots),
the optima among them (stars) and xi = pi/2 (gray circle); (b) prior and
posterior 95% regions of theta at xi = 0, pi/8 and pi/2 with lines of
constant b^T theta; (c) prior and posterior densities of the signed
discrepancy at the same designs (centered; the posterior covariance does not
depend on the outcome).

Reads results/linear_gaussian/exact.json (from
experiments/linear_gaussian/exact_values.py). Run from the repository root:

    python figures/linear_gaussian_mechanism.py

writes figures/output/linear-gaussian-mechanism.pdf and .png. Runtime about 2 s.
"""
#%%
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
NAME = 'linear-gaussian-mechanism'


def ellipse(ax, cov, chi2_quantile, **kw):
    """Draw the centered 95% region of a bivariate Gaussian with covariance ``cov``."""
    vals, vecs = np.linalg.eigh(np.asarray(cov))
    r = np.sqrt(chi2_quantile)
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    ax.add_patch(Ellipse((0, 0), 2*r*np.sqrt(vals[1]), 2*r*np.sqrt(vals[0]), angle=angle, fill=False, **kw))


def draw(data: dict):
    curves, regions = data['curves'], data['regions']
    b = np.asarray(data['settings']['prediction_vector'])
    chi2 = regions['chi2_quantile']
    grid = np.asarray(curves['angles'])
    up, us, uk = (np.asarray(curves[k]) for k in ('parameter', 'signed', 'kl'))
    cand = np.asarray(data['designs'])

    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
                         'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7})
    col_par, col_val, col_prior, col_low = 'tab:orange', 'tab:blue', 'black', '0.55'
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.45), constrained_layout=True)

    ax = axs[0]
    deg = np.degrees(grid)
    ax.plot(deg, up, color=col_par, lw=1.4, label=r'Parameters $\Theta$')
    ax.plot(deg, us, color=col_val, lw=1.4, label=r'Signed discrepancy')
    ax.plot(deg, uk, color=col_val, lw=1.4, ls='--', label=r'KL discrepancy')
    cdeg = np.degrees(cand)
    # Candidate dots are placed on the plotted 1-degree curves (linear
    # interpolation), and the optimum stars are placed at the curve points
    # nearest 0 and 22.5 degrees, as in the published figure.
    for vals, c in [(up, col_par), (us, col_val), (uk, col_val)]:
        ax.plot(cdeg, np.interp(cdeg, deg, vals), 'o', ms=2.5, color=c)
    ax.plot(0, up[0], '*', ms=9, color=col_par, mec='k', mew=0.4, zorder=5)
    i8 = np.argmin(abs(deg-22.5))
    ax.plot(22.5, us[i8], '*', ms=9, color=col_val, mec='k', mew=0.4, zorder=5)
    ax.plot(22.5, uk[i8], '*', ms=9, color=col_val, mec='k', mew=0.4, zorder=5)
    ax.plot(90, us[-1], 'o', ms=5, color=col_low, mec='k', mew=0.4, zorder=5)
    ax.set_xlabel(r'Learning angle $\xi$ (radians)')
    ax.set_ylabel('Expected information gain (nats)')
    # Positions are in degrees; the axis is linear, so the labels are exact.
    ax.set_xticks([0, 22.5, 45, 67.5, 90], ['0', r'$\pi/8$', r'$\pi/4$', r'$3\pi/8$', r'$\pi/2$'])
    ax.set_title('(a) Exact EIG')
    ax.legend(loc='lower left', frameon=False)

    ax = axs[1]
    lim = 2.6
    for c0 in np.arange(-6, 6.01, 0.75):  # level lines of b^T theta
        t1 = np.linspace(-lim, lim, 2)
        ax.plot(t1, (c0-t1)/b[1], color='0.85', lw=0.6, zorder=0)
    posterior = regions['posterior_covariance']
    ellipse(ax, regions['prior_covariance'], chi2, color=col_prior, ls='--', lw=1.0)
    ellipse(ax, posterior['pi/2'], chi2, color=col_low, lw=1.2)
    ellipse(ax, posterior['0'], chi2, color=col_par, lw=1.4)
    ellipse(ax, posterior['pi/8'], chi2, color=col_val, lw=1.4)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.set_xlabel(r'$\theta_1$ (centered)')
    ax.set_ylabel(r'$\theta_2$ (centered)')
    ax.set_title(r'(b) 95% regions of $\Theta$')
    ax.text(0.98, 0.02, 'gray lines: constant $b^\\top\\theta$', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=6.5, color='0.4')

    ax = axs[2]
    sd0 = regions['prior_sd_signed']
    s = np.linspace(-3.5, 3.5, 701)
    ax.plot(s, norm.pdf(s, 0, sd0), color=col_prior, ls='--', lw=1.0, label=f'Prior (sd {sd0:.2f})')
    for name, c, lab in [('pi/2', col_low, r'$\xi=\pi/2$'), ('0', col_par, r'$\xi=0$'),
                         ('pi/8', col_val, r'$\xi=\pi/8$')]:
        sd = regions['posterior_sd_signed'][name]
        ax.plot(s, norm.pdf(s, 0, sd), color=c, lw=1.4, label=f'{lab} (sd {sd:.2f})')
    ax.set_xlabel(r'$b^\top\theta$ (centered)')
    ax.set_ylabel('Posterior density')
    ax.set_title('(c) Signed discrepancy')
    ax.legend(loc='upper left', frameon=False, fontsize=6.5)
    ax.set_ylim(0, 2.05)

    for a in axs:
        a.spines[['top', 'right']].set_visible(False)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--results', default=str(ROOT/'results'),
                        help='folder with the result files (default: results/)')
    parser.add_argument('--output-dir', default=str(ROOT/'figures'/'output'),
                        help='folder for the PDF and PNG (default: figures/output/)')
    args = parser.parse_args(argv)
    fig = draw(json.loads((Path(args.results)/'linear_gaussian'/'exact.json').read_text()))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/f'{NAME}.pdf', metadata={'CreationDate': None})
    fig.savefig(out/f'{NAME}.png', dpi=200)
    print(f'wrote {out/NAME}.pdf and .png')


if __name__ == '__main__':
    sys.exit(main())

# %%
