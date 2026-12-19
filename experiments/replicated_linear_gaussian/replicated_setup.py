"""Shared setup of the replicated linear-Gaussian example (Section 4.5, vector learning observations).

The learning experiment of the linear-Gaussian example (Section 4.2) is
repeated m times with independent noise,

    Y_i = a(xi)^T theta + eps_i,  eps_i ~ N(0, 0.3^2),  i = 1, ..., m,

and the forward-simulation estimators receive either the vector Y in R^m
("vector" input) or its mean, a sufficient statistic with noise SD
0.3 / sqrt(m) ("mean" input). Both inputs carry the same information, so
their exact EIGs are those of the scalar example with noise SD 0.3 / sqrt(m).

This module holds the settings, the simulated pools, the exact EIGs and the
exact densities used by ``run.py``, ``run_full_covariance.py`` and
``summarize.py`` (imported as ``replicated_setup``). Exact densities enter
diagnostics only (the conditional KL gaps and the marginal error); the
estimates use the Sobol marginal.

Imported by the scripts in this folder; nothing here takes more than a second
except drawing the pools (about one second).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from gooed.estimators.likelihood_kernel import ForwardMarginal
from gooed.exact.linear_gaussian import PREDICTION_VECTOR, VALIDATION_SD, kl_eig
from gooed.models import make_model
from gooed.rng import REPETITION_STRIDE, derived_seed, named_rng
from gooed.simulation import sobol_prior_bank

SEED = 731905
REPETITIONS = 3
REPLICATES = (1, 4, 16, 64)
INPUTS = ('vector', 'mean')
# The nine candidate angles of Section 4.2, as Python floats: the angle is a
# key of the BA seed stream, and the key type matters.
ANGLES = tuple(float(x) for x in np.linspace(0, np.pi/2, 9))
METRICS = ('signed', 'kl')
# Large budget of the appendix budget table, with 65,536 evaluation pairs.
BUDGET = dict(n_train=65536, n_tune=4096, n_eval=65536, n_marginal=16384)
QUICK_BUDGET = dict(n_train=2048, n_tune=512, n_eval=2048, n_marginal=512)
KL_QUADRATURE_ORDER = 1024
# Noise is drawn for this many replicates and the first m columns are used,
# so every m and both inputs share the same draws.
MAX_REPLICATES = 64


def repetition_seed(rep: int) -> int:
    return SEED + REPETITION_STRIDE*rep


def seed_input_key(input_kind: str) -> str:
    """Key of the BA seed stream for an input ('scalar' for the mean input)."""
    return {'vector': 'vector', 'mean': 'scalar'}[input_kind]


def simulate_pools(model, seed: int, budget: dict) -> dict:
    """Training, tuning and evaluation pools: prior draws, signed discrepancy and noise.

    The stream keys (seed, role, 'theta' | 'noise') carry no model name, and
    the evaluation role is 'eval'.
    """
    pools = {}
    for role, n in [('train', budget['n_train']), ('tune', budget['n_tune']), ('eval', budget['n_eval'])]:
        theta = model.sample_prior(n, named_rng(seed, role, 'theta'))
        pools[role] = dict(theta=theta, s=theta @ PREDICTION_VECTOR,
                           noise=named_rng(seed, role, 'noise').normal(size=(n, MAX_REPLICATES)))
    return pools


def marginal_bank(model, seed: int, n: int) -> np.ndarray:
    """Scrambled Sobol prior points of the forward marginal r(y)."""
    return sobol_prior_bank(model, n, derived_seed(seed, 'marginal'))


def discrepancy_values(s: np.ndarray, metric: str) -> np.ndarray:
    """Signed discrepancy S = b^T theta (reference mean 0) or KL discrepancy S^2 / (2 sigma_v^2)."""
    return s.copy() if metric == 'signed' else s**2/(2*VALIDATION_SD**2)


def exact_eig(metric: str, angle: float, m: int, model) -> float:
    """Exact EIG of the m-replicate experiment (that of the scalar example with noise SD 0.3 / sqrt(m))."""
    sd = model.noise_sd/np.sqrt(m)
    if metric == 'signed':
        a = np.array([np.cos(angle), np.sin(angle)])
        b = PREDICTION_VECTOR
        C = model.prior_cov
        # Written out (with a^T C b) rather than calling signed_eig: the evaluation order fixes the
        # last digits of the exact values used in the paper.
        c = a @ C @ b
        return float(-.5*np.log1p(-c*c/((b @ C @ b)*(a @ C @ a+sd**2))))
    return kl_eig(make_model('linear_gaussian', noise_sd=sd), [angle], order=KL_QUADRATURE_ORDER)


def log_normal_equicorrelated(r, c: float, sd: float) -> np.ndarray:
    """log N(r; 0, c 11^T + sd^2 I) for rows r in R^m (Sherman-Morrison)."""
    r = np.asarray(r, dtype=float)
    if r.ndim == 1:
        r = r[:, None]
    m = r.shape[1]
    s2 = sd**2
    total = r.sum(axis=1)
    quad = (np.einsum('ij,ij->i', r, r)-c*total**2/(s2+m*c))/s2
    logdet = (m-1)*np.log(s2)+np.log(s2+m*c)
    return -.5*(quad+logdet+m*np.log(2*np.pi))


class AngleSetup:
    """Observations, exact densities and Sobol marginal at one angle for one input.

    ``y[role]`` are the learning data the estimators receive ((n, m) for the
    vector input, (n,) for the mean), ``means_train`` the matching noise-free
    training means, ``noise_sd`` the per-entry noise SD of the input,
    ``marginal`` the Sobol likelihood mixture r and ``log_marginal_exact`` the
    exact log density of the evaluation data.
    """

    def __init__(self, model, pools: dict, marginal_theta: np.ndarray, angle: float, m: int,
                 input_kind: str):
        sd = model.noise_sd
        C = model.prior_cov
        b = PREDICTION_VECTOR
        var_s = float(b @ C @ b)
        a = np.array([np.cos(angle), np.sin(angle)])
        self.v_a, c = float(a @ C @ a), float(a @ C @ b)
        # S = b^T theta and the noise-free observation a^T theta are jointly
        # Gaussian: a^T theta | S ~ N(beta S, tau2).
        self.beta, self.tau2 = c/var_s, self.v_a-c*c/var_s
        self.m, self.input_kind, self.sd = m, input_kind, sd
        means = {role: p['theta'] @ a for role, p in pools.items()}
        if input_kind == 'vector':
            self.y = {role: means[role][:, None]+sd*pools[role]['noise'][:, :m] for role in pools}
            self.means_train = np.repeat(means['train'][:, None], m, axis=1)
            self.noise_sd = sd
            self.marginal = ForwardMarginal(np.repeat((marginal_theta @ a)[:, None], m, axis=1), sd)
            self.log_marginal_exact = log_normal_equicorrelated(self.y['eval'], self.v_a, sd)
        elif input_kind == 'mean':
            sde = sd/np.sqrt(m)
            self.y = {role: means[role]+sd*pools[role]['noise'][:, :m].mean(axis=1) for role in pools}
            self.means_train = means['train']
            self.noise_sd = sde
            self.marginal = ForwardMarginal(marginal_theta @ a, sde)
            self.log_marginal_exact = norm.logpdf(self.y['eval'], scale=np.sqrt(self.v_a+sde**2))
        else:
            raise ValueError(input_kind)

    def exact_log_conditional(self, s_eval: np.ndarray, metric: str) -> np.ndarray:
        """Exact log p(y | z) at the evaluation pairs.

        For the KL discrepancy, z fixes |S|, and y given z is the equal-weight
        mixture over S = +|S| and S = -|S| (S is symmetric about zero).
        """
        roots = [s_eval] if metric == 'signed' else [np.abs(s_eval), -np.abs(s_eval)]
        y = self.y['eval']
        if self.input_kind == 'vector':
            parts = [log_normal_equicorrelated(y-self.beta*r[:, None], self.tau2, self.sd) for r in roots]
        else:
            sde = self.sd/np.sqrt(self.m)
            parts = [norm.logpdf(y, self.beta*r, np.sqrt(self.tau2+sde**2)) for r in roots]
        return parts[0] if len(parts) == 1 else np.logaddexp(*parts)-np.log(2)
