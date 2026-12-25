"""Exact expected information gains for the linear-Gaussian example (Section 4.2).

The learning observation is Y = a(xi)^T theta + eps with a(xi) = (cos xi, sin xi)
and Gaussian prior and noise, so (theta, Y) is jointly Gaussian. The signed
discrepancy S = b^T theta - mu_ref is jointly Gaussian with Y, and the KL
discrepancy is a quadratic function of S.

Two families of functions are provided.

Model-based (take a ``Model`` from ``gooed.models``):
  ``posterior``  exact Gaussian posterior (also used by the exact-posterior
                 control of the mean-and-variance example);
  ``parameter_eig``, ``signed_eig``  closed forms;
  ``kl_eig``  EIG of the KL discrepancy by two-dimensional Gauss-Hermite
              quadrature (the reference values of the forward-estimator
              check and of the replicated-observation study).

Angle-based (take the angle xi and the example constants), used for the
Section 4.2 figure and the numbers quoted with it:
  ``posterior_covariance``, ``parameter_eig_angle``, ``signed_eig_angle``,
  ``kl_eig_grid`` (KL-discrepancy EIG I(|S|; Y) by a Riemann sum on an (S, Y) grid).

Each function takes well under a second.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import logsumexp, roots_hermite
from scipy.stats import norm

from ..models import make_model

# Constants of the linear-Gaussian example (Section 4.2), from gooed.models.
# The prior covariance is written out: the model stores the prior SDs
# (1, sqrt(0.5)), whose square is 0.5 plus one unit in the last place, and the
# angle-based closed forms use 0.5 exactly.
_CONFIG = make_model('linear_gaussian').config
PRIOR_COV = np.diag([1.0, 0.5])
PREDICTION_VECTOR = np.asarray(_CONFIG['prediction_vector'], dtype=float)
NOISE_SD = float(_CONFIG['noise_sd'])
VALIDATION_SD = float(_CONFIG['validation_sd'])


@lru_cache(maxsize=64)
def _hermgauss(order):
    return roots_hermite(order)


def _log_normal(x, mean, var):
    return -.5*(np.log(2*np.pi*var)+(x-mean)**2/var)


def _joint_gaussian(model, design):
    """Means, variances and covariance of (b^T theta, Y)."""
    a = model.learning_vector(design)
    b = np.asarray(model.config.get('prediction_vector', [1., 0.]), dtype=float)
    C = model.prior_cov
    m = model.prior_mean
    vx = float(b@C@b)
    vy = float(a@C@a+model.noise_sd**2)
    cross = float(b@C@a)
    return a, b, float(b@m), float(a@m), vx, vy, cross


def posterior(model, design, y):
    """Exact posterior (mean, covariance) of theta given y for a linear learning model.

    A scalar y gives a mean of shape (p,); an array of outcomes gives (n, p).
    """
    a = model.learning_vector(design)
    C = model.prior_cov
    m = model.prior_mean
    variance = float(a@C@a+model.noise_sd**2)
    gain = C@a/variance
    values = np.asarray(y, dtype=float)
    means = m+(values-float(a@m))[..., None]*gain
    cov = C-np.outer(C@a, C@a)/variance
    return means, (cov+cov.T)/2


def parameter_eig(model, design) -> float:
    """Parameter EIG I(theta; Y) = log(1 + a^T C a / noise^2) / 2.

    For the mean-and-variance example this is also the predictive EIG.
    """
    a = model.learning_vector(design)
    C = model.prior_cov
    return float(.5*np.log1p((a@C@a)/model.noise_sd**2))


def signed_eig(model, design) -> float:
    """EIG of the signed discrepancy, -log(1 - rho^2) / 2 with rho = corr(b^T theta, Y)."""
    if model.name != 'linear_gaussian':
        raise ValueError('The signed-discrepancy formula applies to the linear-Gaussian example.')
    _, _, _, _, vx, vy, cross = _joint_gaussian(model, design)
    return float(-.5*np.log1p(-cross*cross/(vx*vy)))


def kl_eig(model, design, reference=None, order: int = 48) -> float:
    """EIG of the KL discrepancy by two-dimensional Gauss-Hermite quadrature.

    With a fixed reference SD the KL discrepancy is a function of
    |b^T theta - mu_ref|. Given its value, Y is a two-component Gaussian
    mixture over the branches b^T theta = mu_ref -/+ radius, weighted by their
    prior densities. The EIG is E[log p(Y | Z) - log p(Y)] over the joint
    Gaussian of (b^T theta, Y).
    """
    if model.name != 'linear_gaussian' or order < 2:
        raise ValueError('Requires the linear_gaussian model and quadrature order >= 2.')
    reference = model.default_reference if reference is None else np.asarray(reference)
    _, _, mx, my, vx, vy, cross = _joint_gaussian(model, design)
    conditional_variance = vy-cross*cross/vx
    nodes, weights = _hermgauss(order)
    nodes = nodes*np.sqrt(2)
    weights = weights/np.sqrt(np.pi)
    x = mx+np.sqrt(vx)*nodes
    y = my+(cross/vx)*(x[:, None]-mx)+np.sqrt(conditional_variance)*nodes[None, :]
    radius = np.abs(x-reference[0])
    branches = np.column_stack((reference[0]-radius, reference[0]+radius))
    log_weights = _log_normal(branches, mx, vx)
    log_weights -= logsumexp(log_weights, axis=1, keepdims=True)
    means = my+(cross/vx)*(branches-mx)
    log_cond = logsumexp(log_weights[:, None, :]+_log_normal(y[:, :, None], means[:, None, :], conditional_variance), axis=2)
    log_evidence = _log_normal(y, my, vy)
    return float(weights@(log_cond-log_evidence)@weights)


def posterior_covariance(xi, prior_cov=PRIOR_COV, noise_sd=NOISE_SD):
    """Posterior covariance of theta at angle xi (independent of the outcome)."""
    a = np.array([np.cos(xi), np.sin(xi)])
    return np.linalg.inv(np.linalg.inv(prior_cov)+np.outer(a, a)/noise_sd**2)


def parameter_eig_angle(xi, prior_cov=PRIOR_COV, noise_sd=NOISE_SD):
    """Parameter EIG, log(det prior cov / det posterior cov) / 2."""
    return 0.5*np.log(np.linalg.det(prior_cov)/np.linalg.det(posterior_covariance(xi, prior_cov, noise_sd)))


def signed_eig_angle(xi, prior_cov=PRIOR_COV, b=PREDICTION_VECTOR, noise_sd=NOISE_SD):
    """Signed-discrepancy EIG, log(prior var / posterior var of b^T theta) / 2."""
    return 0.5*np.log(b@prior_cov@b/(b@posterior_covariance(xi, prior_cov, noise_sd)@b))


def kl_eig_grid(xi, n_s=1401, n_y=1201, prior_cov=PRIOR_COV, b=PREDICTION_VECTOR, noise_sd=NOISE_SD):
    """KL-discrepancy EIG I(|S|; Y) by a Riemann sum on an (S, Y) grid.

    The reference mean is zero, so the KL discrepancy is a function of |S|
    with S = b^T theta. Y | S is Gaussian and S is symmetric, so
    p(y | |s|) is the average of p(y | s) and p(y | -s). The grid spans +/-7
    SDs of S and of Y.
    """
    a = np.array([np.cos(xi), np.sin(xi)])
    vs = b@prior_cov@b
    vy = a@prior_cov@a+noise_sd**2
    c = b@prior_cov@a
    s = np.linspace(-7, 7, n_s)*np.sqrt(vs)
    ds = s[1]-s[0]
    y = np.linspace(-7, 7, n_y)*np.sqrt(vy)
    dy = y[1]-y[0]
    m = c/vs*s
    v = vy-c**2/vs
    ps = norm.pdf(s, 0, np.sqrt(vs))
    pys = norm.pdf(y[None, :], m[:, None], np.sqrt(v))
    py_abs = 0.5*(pys+pys[::-1])
    py = norm.pdf(y, 0, np.sqrt(vy))
    # The tiny constant only guards log(0) in the far corners of the grid.
    return float(np.sum(ps[:, None]*pys*np.log(py_abs/py[None, :]+1e-300))*ds*dy)
