"""Kernel-mixture estimates of the thermal validation EIG for shifted references and of the predictive EIG.

Supports Section 4.4 (fixed reference: the kernel mixture reproduces the
exact gains of the validation optimum over the parameter optimum as 0.241,
0.278 and 0.324 nats) and the appendix "Fixed and shifted references"
(kernel-mixture RMSEs of at most 0.0050 nats, gains 0.2414 +- 0.0018,
0.2778 +- 0.0019, 0.3242 +- 0.0018 nats); the summary is computed by
``summary.py``.

Targets, at each of the nine candidates:
  kl_0, kl_20, kl_50   validation EIG with the KL discrepancy against the
                       reference N(F(0.05, 400000) + shift, 10^2), shift 0, 20, 50 degC;
  predictive           EIG in the validation prediction F(theta) itself.
For each target the kernel conditional density of Y given the target is fitted
to 65,536 training pairs, tuned on 4,096 pairs (k in {128, 512, 2048},
extended to 4,096, 8,192 and then the full bank while the largest value is
selected; alpha in {1e-6, 1e-4, 1e-3, 0.01, 0.05}), and the kernel-mixture
estimate is averaged over 32,768 evaluation pairs, with the marginal density
of Y from 16,384 scrambled Sobol prior points.

Random streams: parameter and noise
banks ``(seed, 'thermal-validation-mechanism', role, 'theta' | 'noise')`` with
roles 'train', 'tune', 'evaluation'; Sobol seed ``derived_seed(seed,
'mechanism', 'marginal')``. All targets and designs share the same draws.
Repetition r uses seed 11973287 + 100003 r (r = 0, 1, 2).

Output (results/thermal/shifted_references/repeat-<r>.json): settings, seed,
references, and per design and target the kernel-mixture estimate
(``kernel_mixture.mean``, with its evaluation-sample SE and quantiles) and the
tuning record (selected k and alpha, tuning scores).

Run from the repository root (one process per repetition, or all in turn):
    python experiments/thermal/shifted_references.py --repetition 0
    python experiments/thermal/shifted_references.py              # r = 0, 1, 2
About 4-8 min per repetition on one core (``--quick``: small banks, under a minute, output to work/quick/).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from gooed.discrepancies import gaussian_kl
from gooed.estimators.likelihood_kernel import ADAPTIVE_K_EXTENSION, ADAPTIVE_K_GRID, ALPHA_GRID, ForwardMarginal
from gooed.io import summary_stats, write_json
from gooed.models import make_model
from gooed.rng import REPETITION_STRIDE, derived_seed
from gooed.simulation import sobol_prior_bank

from thermal_setup import (RESULTS, designs, learning_data, output_path, parameter_bank, refuse_existing,
                           tune_adaptive_kernel)

SETTINGS = dict(
    seed=11973287,
    reference_mean_shifts=[0.0, 20.0, 50.0],   # degC, added to F(0.05, 400000)
    reference_sd=10.0,
    banks=dict(train=65536, tune=4096, evaluation=32768),
    n_train=65536,
    n_marginal=16384,
    k_grid=list(ADAPTIVE_K_GRID), k_extension=list(ADAPTIVE_K_EXTENSION), extend_to_bank=True,
    alpha_grid=list(ALPHA_GRID),
)
QUICK = dict(banks=dict(train=2048, tune=512, evaluation=1024), n_train=2048, n_marginal=512)
STREAM = 'thermal-validation-mechanism'


def references(model, settings) -> dict:
    """Shifted KL references [mean, SD] keyed by target name."""
    centre = float(model.default_reference[0])   # F(0.05, 400000)
    return {f'kl_{int(s)}': np.array([centre+s, settings['reference_sd']]) for s in settings['reference_mean_shifts']}


def target_values(bank, name, refs, n=None):
    """Conditioning variable of a target: the KL discrepancy, or F itself for 'predictive'."""
    use = slice(None) if n is None else slice(0, n)
    if name == 'predictive':
        return bank['prediction'][use]
    return gaussian_kl(refs[name][0], refs[name][1], bank['prediction'][use], bank['sd'][use])


def run(repetition: int, settings: dict, log=print) -> dict:
    model = make_model('thermal')
    seed = settings['seed']+REPETITION_STRIDE*repetition
    refs = references(model, settings)
    names = [*refs, 'predictive']
    banks = {role: parameter_bank(model, n, seed, STREAM, role) for role, n in settings['banks'].items()}
    # The Sobol seed has its own key ('mechanism'), not the bank stream key.
    marginal_seed = derived_seed(seed, 'mechanism', 'marginal')
    theta_marginal = sobol_prior_bank(model, settings['n_marginal'], marginal_seed)
    n = settings['n_train']
    rows = []
    started = time.perf_counter()
    for di, design in enumerate(designs()):
        tick = time.perf_counter()
        data = {role: learning_data(model, bank, design) for role, bank in banks.items()}
        train_means, _ = data['train']
        _, tune_y = data['tune']
        _, y = data['evaluation']
        marginal = ForwardMarginal(model.learning_mean(theta_marginal, design), model.noise_sd)
        log_r, log_r_tune = marginal.log_prob(y), marginal.log_prob(tune_y)
        estimates = {}
        for name in names:
            fit = tune_adaptive_kernel(target_values(banks['train'], name, refs, n), train_means[:n],
                                       target_values(banks['tune'], name, refs), tune_y, model.noise_sd, log_r_tune)
            values = fit.estimates(target_values(banks['evaluation'], name, refs), y, log_r)
            estimates[name] = dict(kernel_mixture=summary_stats(values['kernel_mixture']), tuning=fit.summary())
        rows.append(dict(design_index=di, design=design, estimates=estimates, seconds=time.perf_counter()-tick))
        log(f'repetition {repetition} design {di}: '
            + ' '.join(f'{name}={estimates[name]["kernel_mixture"]["mean"]:.4f}' for name in names)
            + f' ({rows[-1]["seconds"]:.0f} s)', flush=True)
    return dict(repetition=repetition, seed=seed, marginal_seed=marginal_seed, targets=names,
                references=refs, settings=settings, rows=rows, seconds=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--repetition', type=int, nargs='+', default=[0, 1, 2],
                        help='repetition(s) r; seed = base seed + 100003 r (default: 0 1 2)')
    parser.add_argument('--seed', type=int, default=SETTINGS['seed'], help='base seed (repetition r adds 100003 r)')
    parser.add_argument('--output', help='result file (only with a single repetition)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='small banks; output to work/quick/')
    args = parser.parse_args()
    if args.output and len(args.repetition) != 1:
        parser.error('--output needs a single repetition')
    settings = dict(SETTINGS, seed=args.seed, **(QUICK if args.quick else {}), quick=args.quick)
    outputs = [output_path(args, RESULTS/'shifted_references'/f'repeat-{r}.json') for r in args.repetition]
    refuse_existing(outputs, args.overwrite)
    for r, output in zip(args.repetition, outputs):
        result = run(r, settings)
        write_json(output, result, overwrite=args.overwrite)
        print(f'wrote {output} ({result["seconds"]:.0f} s)')


if __name__ == '__main__':
    main()
