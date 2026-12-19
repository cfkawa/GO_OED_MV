"""Check of the forward-simulation estimators on the linear-Gaussian example (Section 4.2).

Supports the check reported at the end of Section 4.2 and in the appendix
section "Linear-Gaussian settings and checks": the likelihood-kernel and BA
estimators are fitted at the angles 0, 0.5 and pi/2 for the signed and KL
discrepancies, with 16,384 and 65,536 training pairs (nested prefixes of one
pool), 4,096 tuning pairs and 65,536 evaluation pairs. The learning marginal
is the exact Gaussian N(0, a^T C0 a + 0.3^2), so the estimates differ from the
exact EIG only through the conditional density q(y | z), and the mean
conditional KL gap E[log p(Y | Z) - log q(Y | Z)] is computed with the exact
conditional density. The exact EIG is the closed form (signed) or
Gauss-Hermite quadrature of order 1,024 (KL; the change from order 512 is
recorded as ``reference_refinement``).

Settings: kernel k tuned on {32, ..., 2048} by mean tuning log likelihood (no
kernel mixture); BA with the paper's settings and network seed equal to the
repetition seed. One repetition per call; the paper uses repetitions 0, 1, 2
with seeds 982417 + 100003 r.

Usage (from the repository root):

    python experiments/linear_gaussian/forward_check.py --repetition 0

writes results/linear_gaussian/forward_check/repeat-0.json; then run
``forward_check_summary.py``. Runtime: about 6 min per repetition on one
core (mostly the 12 BA fits). ``--quick`` runs tiny budgets into work/quick/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

from gooed.estimators.likelihood_kernel import WIDE_K_GRID, tune_kernel
from gooed.estimators.variational import BA_OPTIONS, fit_ba
from gooed.exact.linear_gaussian import PREDICTION_VECTOR, VALIDATION_SD, kl_eig, signed_eig
from gooed.io import repo_root, summary_stats, write_json
from gooed.models import make_model
from gooed.rng import REPETITION_STRIDE, named_rng

SEED = 982417
ANGLES = (0., .5, float(np.pi/2))
METRICS = ('signed', 'kl')
POOLS = dict(train=65536, tune=4096, eval=65536)
TRAINING_SIZES = (16384, 65536)
QUICK_POOLS = dict(train=2048, tune=512, eval=2048)
QUICK_TRAINING_SIZES = (1024, 2048)
KL_QUADRATURE_ORDER = 1024
RESULTS = Path('results/linear_gaussian/forward_check')


def run_repetition(rep: int, *, pools_n=POOLS, training_sizes=TRAINING_SIZES, ba_options=None, log=print) -> dict:
    model = make_model('linear_gaussian')
    seed = SEED+REPETITION_STRIDE*rep
    ba_options = dict(BA_OPTIONS if ba_options is None else ba_options)
    # Streams (seed, role, 'theta' | 'noise') without the model name, with the
    # evaluation role named 'eval'.
    pools = {}
    for role, n in pools_n.items():
        theta = model.sample_prior(n, named_rng(seed, role, 'theta'))
        pools[role] = dict(theta=theta, s=theta @ PREDICTION_VECTOR,
                           noise=named_rng(seed, role, 'noise').normal(size=n))
    var_s = float(PREDICTION_VECTOR @ model.prior_cov @ PREDICTION_VECTOR)
    result = dict(repetition=rep, seed=seed,
                  settings=dict(base_seed=SEED, angles=list(ANGLES), metrics=list(METRICS),
                                pools=dict(pools_n), training_sizes=list(training_sizes),
                                k_grid=list(WIDE_K_GRID), ba=ba_options, kl_quadrature_order=KL_QUADRATURE_ORDER,
                                marginal='exact Gaussian'),
                  rows=[])
    started = time.perf_counter()
    for angle in ANGLES:
        a = np.array([np.cos(angle), np.sin(angle)])
        var_y = float(a @ model.prior_cov @ a+model.noise_sd**2)
        cov = float(a @ model.prior_cov @ PREDICTION_VECTOR)
        # Y | S ~ N(beta S, tau^2) with S = b^T theta.
        beta = cov/var_s
        tau = np.sqrt(var_y-cov**2/var_s)
        means = {role: p['theta'] @ a for role, p in pools.items()}
        y = {role: means[role]+model.noise_sd*p['noise'] for role, p in pools.items()}
        log_marginal = norm.logpdf(y['eval'], scale=np.sqrt(var_y))
        for metric in METRICS:
            if metric == 'signed':
                z = {role: p['s'].copy() for role, p in pools.items()}
                truth = norm.logpdf(y['eval'], loc=beta*z['eval'], scale=tau)
                reference, refinement = signed_eig(model, [angle]), 0.
            else:
                z = {role: p['s']**2/(2*VALIDATION_SD**2) for role, p in pools.items()}
                # z fixes |S|; Y | z is the equal mixture over S = +|S| and S = -|S|.
                root = np.sqrt(2*VALIDATION_SD**2*z['eval'])
                truth = np.logaddexp(norm.logpdf(y['eval'], beta*root, tau),
                                     norm.logpdf(y['eval'], -beta*root, tau))-np.log(2)
                reference = kl_eig(model, [angle], order=KL_QUADRATURE_ORDER)
                refinement = reference-kl_eig(model, [angle], order=KL_QUADRATURE_ORDER//2)
            for n in training_sizes:
                row = dict(angle=angle, metric=metric, n_train=n, reference=reference,
                           reference_refinement=refinement, exact_density_mc=summary_stats(truth-log_marginal))
                tick = time.perf_counter()
                fit = tune_kernel(z['train'][:n], means['train'][:n], z['tune'], y['tune'], model.noise_sd,
                                  k_grid=WIDE_K_GRID)
                log_q = fit.log_prob(z['eval'], y['eval'])
                row['kernel'] = dict(estimate=summary_stats(log_q-log_marginal), gap=summary_stats(truth-log_q),
                                     selected_k=fit.k, k_trials=fit.k_trials, seconds=time.perf_counter()-tick)
                tick = time.perf_counter()
                ba = fit_ba(z['train'][:n], y['train'][:n], z['tune'], y['tune'], seed=seed, **ba_options)
                log_q = ba.log_prob(z['eval'], y['eval'])
                row['ba'] = dict(estimate=summary_stats(log_q-log_marginal), gap=summary_stats(truth-log_q),
                                 **{key: value for key, value in ba.summary().items() if key != 'fit_seconds'},
                                 seconds=time.perf_counter()-tick)
                result['rows'].append(row)
                log(f'rep {rep} angle {angle:.4f} {metric} n={n}: exact {reference:.5f}  '
                    f'kernel {row["kernel"]["estimate"]["mean"]:.5f} (k={fit.k}, gap {row["kernel"]["gap"]["mean"]:.5f})  '
                    f'BA {row["ba"]["estimate"]["mean"]:.5f} (gap {row["ba"]["gap"]["mean"]:.5f})')
    result['seconds'] = time.perf_counter()-started
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--repetition', type=int, required=True, help='repetition r (seed 982417 + 100003 r)')
    parser.add_argument('--output', help='result JSON (default: results/linear_gaussian/forward_check/repeat-<r>.json)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--quick', action='store_true', help='tiny budgets and 10 BA epochs, written to work/quick/')
    args = parser.parse_args(argv)
    root = repo_root()
    if args.quick:
        options = dict(pools_n=QUICK_POOLS, training_sizes=QUICK_TRAINING_SIZES, ba_options=dict(BA_OPTIONS, epochs=10))
        default = root/'work/quick/linear_gaussian/forward_check'/f'repeat-{args.repetition}.json'
    else:
        options = {}
        default = root/RESULTS/f'repeat-{args.repetition}.json'
    output = Path(args.output) if args.output else default
    if output.exists() and not args.overwrite:
        parser.error(f'{output} exists; pass --overwrite to replace it.')
    result = run_repetition(args.repetition, log=lambda text: print(text, flush=True), **options)
    write_json(output, result, overwrite=args.overwrite)
    print(f'wrote {output} ({result["seconds"]:.0f} s)')


if __name__ == '__main__':
    sys.exit(main())
