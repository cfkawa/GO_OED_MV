"""Figure "thermal mechanism" (thermal-mechanism.pdf, Section 4.4).

Panels:
  (a) exact EIG in the parameters against exact EIG in the discrepancy for the
      nine candidates, with the parameter optimum (orange), the validation
      optimum (blue) and the low-EIG design (gray) marked;
  (b) prior and posterior 90% highest-density regions of (k, c_v) for one
      prior-predictive outcome (the one with the median difference in realized
      discrepancy information), with lines of constant F and the generating
      parameter marked by a cross;
  (c) prior and posterior densities of |F - mu_ref| for the same outcome;
  (d) histograms of the realized discrepancy information over 1,000
      prior-predictive outcomes, with the exact validation EIGs dotted.
All posteriors are exact, computed on grids (``gooed.exact.thermal.PosteriorGrids``).

Reads results/thermal/exact.json and results/thermal/realized_information.json
(experiments/thermal/exact.py and realized_information.py); writes
figures/output/thermal-mechanism.pdf and .png.

Run from the repository root:
    python figures/thermal_mechanism.py
About 5 s.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from gooed.exact import thermal as tx

ROOT = Path(__file__).resolve().parents[1]
NAME = 'thermal-mechanism'
ROLES = ('low', 'parameter', 'validation')
COLORS = {'low': '0.55', 'parameter': 'tab:orange', 'validation': 'tab:blue'}
NAMES = {'validation': 'Validation optimum', 'parameter': 'Parameter optimum', 'low': 'Low-EIG design'}


def hpd_level(p, mass=0.9):
    """Density level enclosing ``mass`` of the gridded probabilities."""
    s = np.sort(p.ravel())[::-1]
    return s[np.searchsorted(np.cumsum(s), mass)]


def design_label(role, design):
    length, time = design
    return f'{NAMES[role]} ({length*1000:.2g} mm, {f"{time:.1f}".removesuffix(".0")} s)'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--results', default=str(ROOT/'results'),
                        help='folder with the result files (default: results/)')
    parser.add_argument('--output-dir', default=str(ROOT/'figures'/'output'),
                        help='folder for the PDF and PNG (default: figures/output/)')
    args = parser.parse_args(argv)
    results = Path(args.results)/'thermal'
    exact = json.loads((results/'exact.json').read_text())
    realized = json.loads((results/'realized_information.json').read_text())
    shift0 = exact['shifts']['0']
    information = shift0['information']
    indices = realized['design_indices']
    designs = {role: realized['designs'][role] for role in ROLES}
    eig = {role: {q: information[q][indices[role]] for q in ('parameter', 'validation')} for role in ROLES}
    rep = realized['representative_outcome']
    info_z = {role: np.asarray(realized['realized_discrepancy_information'][role]) for role in ROLES}
    grids = tx.PosteriorGrids(realized['reference_mean'], **realized['settings']['grids'])
    means = {role: grids.learning_means(tuple(designs[role])) for role in ROLES}

    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
                         'legend.fontsize': 6.8, 'xtick.labelsize': 7, 'ytick.labelsize': 7})
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 5.0), constrained_layout=True)

    ax = axs[0, 0]
    ax.plot(information['parameter'], information['validation'], 'o', ms=3.5, color='0.75', mec='none', zorder=1)
    for role in ROLES:
        ax.plot(eig[role]['parameter'], eig[role]['validation'], 'o', ms=6, color=COLORS[role], mec='k', mew=0.5,
                zorder=3)
    ax.set_xlabel('EIG in the parameters (nats)')
    ax.set_ylabel('EIG in the discrepancy (nats)')
    ax.set_title('(a) Exact EIG of the candidates')

    ax = axs[0, 1]
    K, C = grids.K, grids.C
    ax.contour(K, C/1e5, tx.validation_response(K, C), levels=np.arange(500, 1300, 25), colors='0.88', linewidths=0.6)
    ax.contour(K, C/1e5, grids.prior_kc, levels=[hpd_level(grids.prior_kc)], colors='k', linestyles='--',
               linewidths=1.0)
    for role in ROLES:
        p = grids.parameter_posterior(means[role][0], rep['y'][role])
        ax.contour(K, C/1e5, p, levels=[hpd_level(p)], colors=[COLORS[role]], linewidths=1.3)
    ax.plot(rep['theta'][0], rep['theta'][1]/1e5, 'k+', ms=6, mew=1.0)
    ax.text(0.98, 0.02, 'gray lines: constant $F$', transform=ax.transAxes, ha='right', va='bottom',
            fontsize=6.5, color='0.4')
    (mk, mc), (sk, sc) = tx.PRIOR_MEAN, tx.PRIOR_SCALE
    ax.set_xlim(mk-3.2*sk, mk+3.2*sk)
    ax.set_ylim((mc-3.2*sc)/1e5, (mc+3.2*sc)/1e5)
    ax.set_xlabel(r'Conductivity $k$ (W m$^{-1}$ $^\circ$C$^{-1}$)')
    ax.set_ylabel(r'Heat capacity $c_{\mathrm{v}}$ ($10^5$ J m$^{-3}$ $^\circ$C$^{-1}$)')
    ax.set_title(r'(b) 90% regions of $(k, c_{\mathrm{v}})$, one outcome')

    ax = axs[1, 0]
    r = grids.kf.r
    dr = r[1]-r[0]
    distance = np.arange(len(grids.prior_z))*dr
    keep = distance > 0
    ax.plot(distance[keep], grids.prior_z[keep]/dr, 'k--', lw=1.0, label='Prior')
    for role in ROLES:
        pz = grids.discrepancy_posterior(means[role][1], rep['y'][role])
        pz /= pz.sum()
        ax.plot(distance[keep], pz[keep]/dr, color=COLORS[role], lw=1.3, label=design_label(role, designs[role]))
    ax.set_xlim(0, 260)
    ax.set_xlabel(r'$|F(k,c_{\mathrm{v}})-\mu_{\mathrm{ref}}|$ ($^\circ$C)')
    ax.set_ylabel('Density')
    ax.set_title('(c) Posterior, one outcome')
    ax.set_ylim(0, ax.get_ylim()[1]*1.45)
    ax.legend(frameon=False, loc='upper right', fontsize=6.0)

    ax = axs[1, 1]
    hi = np.quantile(np.concatenate([info_z[role] for role in ROLES]), 0.98)
    bins = np.linspace(0, hi, 36)
    for role in ROLES:
        ax.hist(info_z[role], bins=bins, color=COLORS[role], histtype='step', lw=1.2, density=True)
        ax.axvline(eig[role]['validation'], color=COLORS[role], lw=1.0, ls=':')
    ax.set_xlabel('Realized information about\nthe discrepancy (nats)')
    ax.set_ylabel('Density over outcomes')
    ax.set_title(f'(d) {len(info_z["validation"]):,} outcomes')
    ax.text(0.97, 0.95, 'dotted lines: exact EIG', transform=ax.transAxes, ha='right', va='top',
            fontsize=6.5, color='0.3')

    for a in axs.ravel():
        a.spines[['top', 'right']].set_visible(False)
    output = Path(args.output_dir)/f'{NAME}.pdf'
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, metadata={'CreationDate': None})
    fig.savefig(output.with_suffix('.png'), dpi=200)
    print(f'wrote {output} and {output.with_suffix(".png").name}')


if __name__ == '__main__':
    main()
