"""Shared setup of the thermal example scripts (Section 4.4).

Candidate designs, output locations, and the forward-simulation banks used by
the shifted-reference runs (``shifted_references.py``) and the prospective
(Version II) runs (``prospective.py``, ``prospective_refinement.py``,
``prospective_ba.py``).

A bank holds prior parameter draws, their validation predictions F(theta)
(with SD 10) and standardized learning noise, drawn from named streams that do
not involve the design; the learning observations of every design are formed
from the same draws (common random numbers), and a shorter bank is a prefix of
a longer one.

Imported by the scripts in this folder (as ``thermal_setup``); building the
banks takes about a second.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from gooed.discrepancies import gaussian_kl
from gooed.estimators.likelihood_kernel import (ADAPTIVE_K_EXTENSION, ADAPTIVE_K_GRID, ALPHA_GRID, ForwardMarginal,
                                                tune_kernel)
from gooed.io import load_designs
from gooed.rng import derived_seed, named_rng
from gooed.simulation import sobol_prior_bank

ROOT = Path(__file__).resolve().parents[2]
DESIGN_FILE = ROOT/'data'/'thermal_candidates.json'
RESULTS = ROOT/'results'/'thermal'
QUICK_RESULTS = ROOT/'work'/'quick'/'thermal'
# Candidate indices: parameter optimum (2 mm, 9.36 s), nominal design
# (10 mm, 65.74 s) and validation optimum (50 mm, 357.64 s).
PARAMETER_OPTIMUM, NOMINAL, VALIDATION_OPTIMUM = 1, 4, 7
FOCAL_INDICES = (PARAMETER_OPTIMUM, NOMINAL, VALIDATION_OPTIMUM)


def designs() -> np.ndarray:
    """The nine candidate designs (L in m, t in s), shape (9, 2)."""
    return load_designs(DESIGN_FILE)


def output_path(args, default: Path) -> Path:
    """Result path: ``--output`` if given, else ``default`` (moved to work/quick/ for ``--quick``)."""
    if args.output is not None:
        return Path(args.output)
    if args.quick:
        return QUICK_RESULTS/default.relative_to(RESULTS)
    return default


def refuse_existing(paths, overwrite: bool):
    """Stop before computing if a result exists and ``--overwrite`` was not given."""
    existing = [str(p) for p in paths if Path(p).exists()]
    if existing and not overwrite:
        sys.exit(f'Result exists: {", ".join(existing)}; pass --overwrite to replace it.')


def parameter_bank(model, n: int, seed: int, stream: str, role: str) -> dict:
    """Prior draws with their validation predictions and standardized learning noise.

    Streams ``(seed, stream, role, 'theta')`` and ``(seed, stream, role, 'noise')``.
    """
    theta = model.sample_prior(n, named_rng(seed, stream, role, 'theta'))
    prediction, sd = model.validation_stats(theta)
    noise = named_rng(seed, stream, role, 'noise').normal(size=n)
    return dict(theta=theta, prediction=prediction, sd=sd, noise=noise)


def learning_data(model, bank: dict, design, n: int | None = None):
    """Learning means G(theta, xi) and observations for the first ``n`` draws of a bank."""
    use = slice(None) if n is None else slice(0, n)
    means = model.learning_mean(bank['theta'][use], design)
    return means, means+model.noise_sd*bank['noise'][use]


def kl_targets(bank: dict, reference, n: int | None = None) -> np.ndarray:
    """KL discrepancy KL(reference || N(F(theta), 10^2)) for the first ``n`` draws of a bank."""
    use = slice(None) if n is None else slice(0, n)
    return gaussian_kl(reference[0], reference[1], bank['prediction'][use], bank['sd'][use])


def tune_adaptive_kernel(z_train, means_train, z_tune, y_tune, noise_sd, log_marginal_tune):
    """Kernel tuning of the thermal runs: k in {128, 512, 2048}, extended upward.

    If the largest k is selected, 4,096 and 8,192 are tried and then the full
    training bank; alpha is then tuned over {1e-6, 1e-4, 1e-3, 0.01, 0.05}
    against the Sobol marginal.
    """
    return tune_kernel(z_train, means_train, z_tune, y_tune, noise_sd,
                       log_marginal_tune=log_marginal_tune, k_grid=ADAPTIVE_K_GRID,
                       alpha_grid=ALPHA_GRID, k_extension=ADAPTIVE_K_EXTENSION, extend_to_bank=True)


# Version II (prospective references). Streams (seed, 'prospective-thermal', role,
# 'theta' | 'noise') with roles 'planning', 'train', 'tune', 'eval', and the Sobol
# seed from (seed, 'prospective-thermal', 'marginal').
VERSION2_STREAM = 'prospective-thermal'
VERSION2 = dict(
    seed=7241983,
    n_scenarios=64,            # reference scenarios per repetition
    n_validation=30,           # validation observations per scenario
    banks=dict(train=65536, tune=4096, eval=32768),
    n_train=16384, n_tune=1024, n_eval=8192,
    n_marginal=4096,           # scrambled Sobol points of the marginal of Y
)
VERSION2_QUICK = dict(n_scenarios=8, banks=dict(train=8192, tune=1024, eval=2048),
                      n_train=2048, n_tune=512, n_eval=1024, n_marginal=512)


def planning_references(model, n: int, n_validation: int, seed: int) -> dict:
    """Prospective reference scenarios.

    Each scenario draws a planning parameter from the prior (independent of
    the learning simulations), simulates ``n_validation`` validation
    observations N(F(theta_v), 10^2), and forms the Gaussian reference from
    their sample mean and unbiased sample SD. Returns theta (n, 2) and
    references (n, 2) = [mean, SD].
    """
    theta = model.sample_prior(n, named_rng(seed, VERSION2_STREAM, 'planning', 'theta'))
    mean, sd = model.validation_stats(theta)
    noise = named_rng(seed, VERSION2_STREAM, 'planning', 'noise').normal(size=(n, n_validation))
    observed = mean[:, None]+sd[:, None]*noise
    references = np.column_stack((observed.mean(axis=1), observed.std(axis=1, ddof=1)))
    if not np.isfinite(references).all() or np.any(references[:, 1] <= 0):
        raise FloatingPointError('Invalid fitted reference.')
    return dict(theta=theta, references=references)


def version2_setup(model, seed: int, settings: dict) -> dict:
    """Scenarios, banks, Sobol marginal points and representative reference of one repetition."""
    planning = planning_references(model, settings['n_scenarios'], settings['n_validation'], seed)
    banks = {role: parameter_bank(model, n, seed, VERSION2_STREAM, role) for role, n in settings['banks'].items()}
    marginal_seed = derived_seed(seed, VERSION2_STREAM, 'marginal')
    theta_marginal = sobol_prior_bank(model, settings['n_marginal'], marginal_seed)
    # Representative reference: F at the prior locations (not a prior-predictive mean), SD 10.
    representative = np.array([float(model.validation_stats(model.prior_mean)[0][0]), model.config['validation_sd']])
    return dict(planning=planning, banks=banks, marginal_seed=marginal_seed, theta_marginal=theta_marginal,
                representative=representative)


def version2_design_data(model, setup: dict, design, settings: dict, n_train: int | None = None) -> dict:
    """Learning data of one design and the Sobol marginal log density at the tuning and evaluation observations."""
    banks = setup['banks']
    n_train = settings['n_train'] if n_train is None else n_train
    train_means, train_y = learning_data(model, banks['train'], design, n_train)
    _, tune_y = learning_data(model, banks['tune'], design, settings['n_tune'])
    _, eval_y = learning_data(model, banks['eval'], design, settings['n_eval'])
    marginal = ForwardMarginal(model.learning_mean(setup['theta_marginal'], design), model.noise_sd)
    return dict(train_means=train_means, train_y=train_y, tune_y=tune_y, eval_y=eval_y,
                log_r=marginal.log_prob(eval_y), log_r_tune=marginal.log_prob(tune_y))


def version2_kernel_mixture(model, setup: dict, data: dict, reference, settings: dict):
    """Kernel-mixture values log q_alpha(y | z) - log r(y) on the evaluation pairs, and the tuned fit."""
    banks = setup['banks']
    n_train = len(data['train_means'])
    fit = tune_adaptive_kernel(kl_targets(banks['train'], reference, n_train), data['train_means'],
                               kl_targets(banks['tune'], reference, settings['n_tune']), data['tune_y'],
                               model.noise_sd, data['log_r_tune'])
    values = fit.estimates(kl_targets(banks['eval'], reference, settings['n_eval']), data['eval_y'], data['log_r'])
    return values['kernel_mixture'], fit
