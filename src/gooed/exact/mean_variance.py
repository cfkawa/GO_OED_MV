"""Exact expected information gains for the mean-and-variance example (Section 4.3).

Model. theta = (theta_1, theta_2) ~ N(0, diag(prior_sd^2)); the learning
experiment at angle xi observes Y = cos(xi) theta_1 + sin(xi) theta_2 + eps,
eps ~ N(0, 0.3^2); the validation prediction is N(theta_1, exp(theta_2)).
The learning marginal is Gaussian, N(0, a^T Sigma a + 0.3^2) with
a = (cos xi, sin xi), so the EIG of a validation discrepancy Z,

    I(Z; Y) = E[log p(Y | Z) - log p(Y)],

needs only the conditional density p(y | z): a mixture of the Gaussian
learning likelihoods over the level set {theta : z(theta) = z}.

KL discrepancy: coarea quadrature. Against the reference N(mu_ref, sd_ref^2),

    z = [t + exp(-t) (1 + (theta_1 - mu_ref)^2 / sd_ref^2) - 1] / 2,
    t = theta_2 - log sd_ref^2.

For a given z the level set is parameterized by t on the interval where
b(t) = t + exp(-t) - 1 <= 2z, with the two branches
theta_1 = mu_ref +/- sqrt(exp(theta_2) (2z - b(t))). By the coarea formula the
level-set measure has density p(theta) / |dz/d theta_1| along t. The interval
is split at fixed theta_2 knots and each piece uses Gauss-Legendre nodes
after a sine-squared map that removes the square-root endpoint singularities
(``kl_level_set``). The EIG is then integrated over z = u / (1 - u) and y by
Gauss-Legendre quadrature (``kl_eig_coarea``). This is the exact KL objective
of Figure "mean-and-variance objectives" (prior SD (1, 1), reference N(0, 1))
and of the reference grid (prior SD (1.1, 1), nine references).

KL discrepancy: Gauss-Hermite check (``kl_eig_gauss_hermite``). The outer
expectation over (theta, eps) uses Gauss-Hermite quadrature instead, with the
same level-set mixture for p(y | z); the paper quotes its agreement with the
coarea values.

Area and Kolmogorov discrepancies: Monte Carlo (``binned_eig_monte_carlo``).
Prior draws are grouped into equal-probability bins of Z; within each bin a
histogram of a^T theta is convolved with the noise density to give p(y | bin),
and the information I(bin; Y) is integrated on a y grid. The KL discrepancy is
included as a control against the coarea values. The discrepancy formulas used
here (``parameter_discrepancy``) are written independently of
``gooed.discrepancies``.

Runtimes on one core: ``kl_eig_coarea`` about 20 s at the paper's settings
for the nine angles (11-21 s per reference with the reference-grid settings);
``kl_eig_gauss_hermite`` about 1.4 min; ``binned_eig_monte_carlo`` with 2e7
draws about 1 min per seed for three discrepancies and nine angles.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr, roots_hermitenorm
from scipy.stats import norm

from ..models import make_model

NOISE_SD = float(make_model('mean_variance').config['noise_sd'])
ANGLES = np.linspace(0, np.pi/2, 9)
"""The nine candidate learning angles k pi / 16, k = 0, ..., 8."""

# Interior knots (in theta_2) that split the level-set parameter interval, so
# that a rare large score reached through a negative theta_2 does not spread
# all nodes over a very wide interval.
_LEVEL_SET_KNOTS = np.array([-12., -8., -4., 0., 4., 8., 12.])


def kl_discrepancy(theta, ref_mean: float = 0., ref_sd: float = 1.) -> np.ndarray:
    """KL(N(ref_mean, ref_sd^2) || N(theta_1, exp(theta_2))) for parameter rows."""
    theta = np.asarray(theta, dtype=float)
    m, s = theta[..., 0], theta[..., 1]
    v = ref_sd**2
    return .5*(s-np.log(v)+np.exp(-s)*(v+(m-ref_mean)**2)-1)


def _b(t):
    """b(t) = t + exp(-t) - 1, with a series near its quadratic minimum at 0."""
    t = np.asarray(t, dtype=float)
    small = np.abs(t) < 1e-3
    series = t*t*(.5+t*(-1/6+t*(1/24+t*(-1/120+t*(1/720-t/5040)))))
    return np.where(small, series, t+np.expm1(-t))


@lru_cache(maxsize=None)
def _sine_rule(order):
    """Gauss-Legendre rule on [0, 1] after the map x = sin^2(u), u in (0, pi/2)."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    u = (nodes+1)*np.pi/4
    return np.sin(u)**2, np.sin(2*u)*weights*np.pi/4


def kl_level_set(z: float, ref_mean: float = 0., ref_sd: float = 1., prior_sd=(1., 1.),
                 order: int = 64):
    """Quadrature of the level set {theta : KL discrepancy = z}.

    Returns (nodes (n, 2), normalized weights (n,), log p_Z(z)). The weighted
    nodes represent the conditional distribution of theta given Z = z, so
    p(y | z) = sum_j w_j N(y; a^T theta_j, noise_sd^2).
    """
    z = float(z)
    r = float(ref_mean)
    v = float(ref_sd)**2
    ps = np.asarray(prior_sd, dtype=float)
    lv = np.log(v)
    if z < 0 or not np.isfinite(z) or order < 8 or v <= 0 or np.any(ps <= 0):
        raise ValueError('Need a finite nonnegative score, order >= 8 and positive scales.')
    if z == 0:
        # Single point (ref_mean, log ref_sd^2); limit of the density of Z at 0.
        theta = np.array([[r, lv]])
        lp = (np.log(2*np.sqrt(2)*np.pi*ref_sd)+norm.logpdf(r, scale=ps[0])
              + norm.logpdf(lv, scale=ps[1]))
        return theta, np.ones(1), float(lp)
    target = 2*z
    left = -max(1., np.log1p(target))
    while float(_b(left)) < target:
        left *= 2
    lo = brentq(lambda t: float(_b(t))-target, left, 0., xtol=np.nextafter(0., 1.), rtol=1e-14)
    hi = brentq(lambda t: float(_b(t))-target, 0., target+2., xtol=np.nextafter(0., 1.), rtol=1e-14)
    # Split at the minimum of b (t = 0) and at fixed theta_2 knots.
    cuts = np.r_[lo, hi, 0., _LEVEL_SET_KNOTS-lv]
    cuts = np.unique(cuts[(cuts >= lo) & (cuts <= hi)])
    fraction, jacobian = _sine_rule(order)
    nodes, log_weights = [], []
    for lower, upper in zip(cuts[:-1], cuts[1:]):
        t = lower+(upper-lower)*fraction
        s = t+lv
        gap = target-_b(t)
        if np.any(gap <= 0):
            raise FloatingPointError('Unresolved level-set endpoint.')
        log_a = s+np.log(gap)                      # log (theta_1 - mu_ref)^2
        finite = log_a < np.log(np.finfo(float).max)
        if not finite.any():
            continue
        s, log_a = s[finite], log_a[finite]
        radius = np.exp(log_a/2)
        for sign in (-1, 1):
            m = r+sign*radius
            # Prior density / |dz/d theta_1| = p(m) p(s) exp(s) / radius, times the rule weight.
            lw = (norm.logpdf(m, scale=ps[0])+norm.logpdf(s, scale=ps[1])+s-log_a/2
                  + np.log((upper-lower)*jacobian[finite]))
            nodes.append(np.column_stack((m, s)))
            log_weights.append(lw)
    theta = np.concatenate(nodes)
    lw = np.concatenate(log_weights)
    lp = float(logsumexp(lw))
    weights = np.exp(lw-lp)
    weights /= weights.sum()
    if not np.isfinite(lp) or not np.isfinite(weights).all():
        raise FloatingPointError('Unresolved discrepancy density.')
    return theta, weights, lp


def kl_eig_coarea(angles=ANGLES, *, ref_mean: float = 0., ref_sd: float = 1., prior_sd=(1., 1.),
                  noise_sd: float = NOISE_SD, score_order: int = 512, observation_order: int = 320,
                  inner_order: int = 128, bound: float = 12.) -> dict:
    """KL-discrepancy EIG at each angle by coarea quadrature.

    z = u / (1 - u) with ``score_order`` Gauss-Legendre nodes in u on (0, 1);
    y with ``observation_order`` Gauss-Legendre nodes on [-bound, bound];
    level sets with ``inner_order`` nodes per piece. Defaults are the settings
    of the mean-and-variance objectives (512, 320, 128, 12); the reference
    grid used (256, 384, 96, 14).

    Returns ``information`` (per angle) and the quadrature masses of p_Z and
    of the joint density (both should be 1), plus the mean and second moment
    of Z under the score quadrature.
    """
    x, w = np.polynomial.legendre.leggauss(score_order)
    u = (x+1)/2
    z = u/(1-u)
    zw = w/2/(1-u)**2
    y, yw = np.polynomial.legendre.leggauss(observation_order)
    y *= bound
    yw *= bound
    angles = np.asarray(angles, dtype=float)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    variance = (directions**2)@(np.asarray(prior_sd, dtype=float)**2)+noise_sd**2
    log_marginal = norm.logpdf(y[:, None], scale=np.sqrt(variance))
    information = np.zeros(len(angles))
    joint_mass = np.zeros(len(angles))
    score_mass = score_mean = score_second = 0.
    for zi, weight in zip(z, zw):
        theta, cw, lp = kl_level_set(zi, ref_mean, ref_sd, prior_sd, inner_order)
        ok = cw > 0
        means = theta[ok]@directions.T
        lw = np.log(cw[ok])
        weight *= np.exp(lp)
        score_mass += weight
        score_mean += weight*zi
        score_second += weight*zi*zi
        for d in range(len(angles)):
            log_q = logsumexp(norm.logpdf(y[:, None], loc=means[:, d], scale=noise_sd)+lw, axis=1)
            joint = weight*yw*np.exp(log_q)
            information[d] += joint@(log_q-log_marginal[:, d])
            joint_mass[d] += joint.sum()
    return dict(information=information, score_mass=float(score_mass), score_mean=float(score_mean),
                score_second_moment=float(score_second), joint_mass=joint_mass)


def kl_eig_gauss_hermite(angles=ANGLES, *, outer_order: int = 128, noise_order: int = 48,
                         inner_order: int = 64, noise_sd: float = NOISE_SD) -> np.ndarray:
    """KL-discrepancy EIG with a Gauss-Hermite outer expectation (standard prior, reference N(0, 1)).

    theta_1, theta_2 and the standardized noise each use probabilists'
    Gauss-Hermite nodes; log p(y | z) comes from ``kl_level_set``. The two
    signs of theta_1 give the same discrepancy and share one level set.
    """
    points, weights = roots_hermitenorm(outer_order)
    weights = weights/np.sqrt(2*np.pi)
    eps, eps_weights = roots_hermitenorm(noise_order)
    eps_weights = eps_weights/np.sqrt(2*np.pi)
    angles = np.asarray(angles, dtype=float)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    information = np.zeros(len(angles))
    for i, m in enumerate(points):
        if m < 0:
            continue
        for j, s in enumerate(points):
            z = kl_discrepancy([m, s])
            theta, cw, _ = kl_level_set(z, order=inner_order)
            positive = cw > 0
            component_means = theta[positive]@directions.T
            lw = np.log(cw[positive])
            for sign in ([1] if m == 0 else [-1, 1]):
                y = np.array([sign*m, s])@directions.T+noise_sd*eps[:, None]
                for d in range(len(angles)):
                    conditional = logsumexp(norm.logpdf(y[:, d, None], component_means[:, d], noise_sd)+lw, axis=1)
                    marginal = norm.logpdf(y[:, d], 0, np.sqrt(1+noise_sd**2))
                    information[d] += weights[i]*weights[j]*np.dot(eps_weights, conditional-marginal)
    return information


def parameter_discrepancy(metric: str, m, s) -> np.ndarray:
    """Discrepancy between N(0, 1) and N(m, exp(s)) for 'kl', 'area' or 'ks'.

    Area: E|m + (sigma - 1) N(0, 1)| (folded normal mean), sigma = exp(s/2).
    Kolmogorov: largest |Phi(x) - Phi((x - m)/sigma)| over the intersections
    of the two densities, the roots of (1 - sigma^2) x^2 - 2 m x + m^2 +
    2 sigma^2 log sigma = 0. Vectorized; independent of ``gooed.discrepancies``.
    """
    m = np.asarray(m, dtype=float)
    s = np.asarray(s, dtype=float)
    if metric == 'kl':
        return .5*(s+np.exp(-s)*(1+m*m)-1)
    sig = np.exp(.5*s)
    if metric == 'area':
        b = np.abs(sig-1)
        with np.errstate(divide='ignore', invalid='ignore'):
            c = np.where(b > 0, m/np.where(b > 0, b, 1), 0.)
            value = b*np.sqrt(2/np.pi)*np.exp(-.5*c*c)+m*(1-2*ndtr(-c))
        return np.where(b > 1e-15, value, np.abs(m))
    if metric == 'ks':
        A = 1-sig**2
        B = -2*m
        C = m*m+2*sig**2*np.log(sig)
        sq = np.sqrt(np.maximum(B*B-4*A*C, 0))
        q = -.5*(B+np.where(B >= 0, 1., -1.)*sq)
        with np.errstate(divide='ignore', invalid='ignore'):
            r1 = np.where(np.abs(A) > 1e-13, q/A, np.where(B != 0, -C/B, np.nan))
            r2 = np.where(q != 0, C/q, r1)
        best = np.zeros(np.broadcast(m, s).shape)
        for r in (r1, r2):
            ok = np.isfinite(r)
            rr = np.where(ok, r, 0.)
            best = np.maximum(best, np.where(ok, np.abs(ndtr((rr-m)/sig)-ndtr(rr)), 0.))
        return best
    raise ValueError(f'Unknown discrepancy {metric!r}.')


def binned_eig_monte_carlo(angles=ANGLES, metrics=('kl', 'area', 'ks'), *, seed: int,
                           n: int = 20_000_000, n_bins: int = 4000, n_u: int = 800,
                           u_bound: float = 6., n_y: int = 1201, noise_sd: float = NOISE_SD) -> dict:
    """EIG of each discrepancy at each angle by Monte Carlo (standard prior, reference N(0, 1)).

    ``n`` prior draws from ``np.random.default_rng(seed)``; Z is cut into
    ``n_bins`` equal-probability bins (empirical quantiles); in each bin,
    u = a^T theta is histogrammed on ``n_u`` bins over [-u_bound, u_bound]
    (values outside are put in the end bins) and the histogram, placed at the
    bin centers, is convolved with N(0, noise_sd^2). This gives p(y | bin) on
    ``n_y`` points spanning +/-8 marginal SDs, and the information
    sum_b P(b) int p(y | b) log(p(y | b) / p(y)) dy is a Riemann sum with the
    exact marginal p(y) = N(0, 1 + noise_sd^2).

    The same draws serve all discrepancies and angles. Returns {metric: array over angles}.
    """
    rng = np.random.default_rng(seed)
    theta = rng.standard_normal((n, 2))
    edges_u = np.linspace(-u_bound, u_bound, n_u+1)
    centers_u = .5*(edges_u[1:]+edges_u[:-1])
    sy = np.sqrt(1+noise_sd**2)
    y = np.linspace(-8*sy, 8*sy, n_y)
    dy = y[1]-y[0]
    kernel = np.exp(-.5*((y[None]-centers_u[:, None])/noise_sd)**2)/(noise_sd*np.sqrt(2*np.pi))
    log_marginal = np.log(np.exp(-.5*(y/sy)**2)/(sy*np.sqrt(2*np.pi)))
    out = {}
    for metric in metrics:
        z = parameter_discrepancy(metric, theta[:, 0], theta[:, 1])
        edges_z = np.quantile(z, np.linspace(0, 1, n_bins+1)[1:-1])
        z_bin = np.searchsorted(edges_z, z)
        del z
        values = np.empty(len(angles))
        for d, xi in enumerate(np.asarray(angles, dtype=float)):
            u = theta@np.array([np.cos(xi), np.sin(xi)])
            u_bin = np.clip(np.searchsorted(edges_u, u)-1, 0, n_u-1)
            # Joint counts of (Z bin, u bin); integer counts are exact in float64.
            counts = np.bincount(z_bin*n_u+u_bin, minlength=n_bins*n_u).reshape(n_bins, n_u).astype(float)
            p_bin = counts.sum(1)/n
            p_y_bin = (counts/counts.sum(1, keepdims=True))@kernel
            with np.errstate(divide='ignore', invalid='ignore'):
                f = np.where(p_y_bin > 0, p_y_bin*(np.log(p_y_bin)-log_marginal[None]), 0.)
            values[d] = float(p_bin@f.sum(1)*dy)
        out[metric] = values
    return out
