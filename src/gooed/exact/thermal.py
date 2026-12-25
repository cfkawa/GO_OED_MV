"""Exact expected information gains of the thermal example by quadrature.

Supports Section 4.4 (thermal example with fixed and prospective references)
and the appendix "Thermal model and exact calculations": the exact parameter,
predictive and validation EIGs of the nine candidates (Version I, for the
initial and shifted references), the exact prospective (Version II) EIG, and
the exact posteriors drawn in the thermal-mechanism figure.

Method. At fixed conductivity k the validation response F(k, c_v) decreases
strictly in the heat capacity c_v, so (k, c_v) -> (k, f) with f = F(k, c_v) is
a bijection. ``kf_grid`` places prior weights on a (k, f) grid with f = mu + r,
inverting F for c_v by interpolation and including the Jacobian |dc_v/df|.
For one design, each grid column (fixed f) is a weighted set of learning
means G(k, c_v(k, f)); binning them on a fine y grid and convolving with the
Gaussian noise kernel gives the density of Y given F = f. Every EIG is then a
difference of entropies of densities of the scalar learning observation Y:

    parameter EIG   = H(Y) - H(noise),
    predictive EIG  = H(Y) - E_F[H(Y | F)],
    validation EIG  = H(Y) - E_Z[H(Y | Z)],

where for the KL discrepancy with equal variances Z = (F - mu_ref)^2 / 200 is
a function of |F - mu_ref| = |r|, so conditioning on Z merges the columns
r and -r.

Version II. The reference from 30 prospective validation observations is
N(mean_w, s_w^2); the reference variance adds a parameter-independent
constant to the KL discrepancy, so the fixed-reference EIG depends on the
scenario only through mean_w. The prospective EIG is therefore the average of
the exact validation EIG V(mu) over the density of mean_w, which is the prior
pushforward of F convolved with N(0, 10^2 / 30) (``reference_mean_weights``).

Grids (paper settings): k on [max(mu_k - 7 s_k, 1e-4), mu_k + 7 s_k] with 400
points; c_v inverted on 6,000 points over +-7 prior SDs; r in [-500, 1200]
degC with 1,701 points (1 degC; ``kf_grid`` states how much prior mass of F
falls outside this window); y on [-60, 960) degC with spacing 0.25 and the
noise kernel truncated at +-80 degC. Doubling the k and f resolutions and
halving the y spacing changes no EIG by more than 1e-4 nats
(experiments/thermal/exact_refinement.py).

Library module (``from gooed.exact import thermal``). One call of ``eigs``
takes about 0.5 s and ``kf_grid`` about 0.2 s.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm

from ..models import make_model

_CONFIG = make_model('thermal').config

PRIOR_MEAN = tuple(_CONFIG['prior_mean'])           # (k, c_v) prior locations
PRIOR_SCALE = tuple(_CONFIG['prior_scale'])         # (k, c_v) prior scales
NOISE_SD = float(_CONFIG['noise_sd'])               # learning noise SD (degC)
REFERENCE_PARAMETER = tuple(_CONFIG['reference_parameter'])
REFERENCE_SD = float(_CONFIG['reference_sd'])

# Observation grid for densities of Y (degC) and half-width of the noise kernel.
Y_LOWER, Y_UPPER, Y_STEP = -60.0, 960.0, 0.25
KERNEL_HALF_WIDTH = 80.0

# F and G below repeat Model.validation_stats and Model.learning_mean of
# gooed.models in broadcasting form for the grids; tests/test_thermal.py
# (test_responses_match_model) checks that the two agree.


def validation_response(k, c):
    """F(k, c_v): six-mode surface temperature of the heated slab (degC)."""
    q, length = _CONFIG['heat_flux'], _CONFIG['validation_length']
    time, initial = _CONFIG['validation_time'], _CONFIG['validation_initial_temperature']
    k, c = np.asarray(k, dtype=float), np.asarray(c, dtype=float)
    fourier = k/c*time/length**2
    modes = np.arange(1, _CONFIG['conduction_modes']+1.0)
    series = np.sum(np.exp(-fourier[..., None]*np.pi**2*modes**2)/modes**2, axis=-1)
    return initial+q*length/k*(fourier+1/3-2/np.pi**2*series)


def learning_response(k, c, length, time):
    """G(k, c_v; L, t): lumped cooling of a slab of thickness L read at time t (degC)."""
    tau = c*length/(_CONFIG['convection_coefficient']+k/length)
    ambient = _CONFIG['ambient_temperature']
    return ambient+(_CONFIG['cooling_initial_temperature']-ambient)*np.exp(-time/tau)


def reference_mean(shift: float = 0.0) -> float:
    """Initial reference mean F(0.05, 400000) = 869.48 degC, plus an optional shift."""
    return float(validation_response(np.array(REFERENCE_PARAMETER[0]), np.array(REFERENCE_PARAMETER[1])))+shift


def representative_reference_mean() -> float:
    """Response at the prior locations, F(0.06187, 402250) = 817.51 degC."""
    return float(validation_response(np.array(PRIOR_MEAN[0]), np.array(PRIOR_MEAN[1])))


def nominal_cooling_time(length: float) -> float:
    """tau_0(L) = c_v L / (h + k / L) at the prior locations (s)."""
    k, c = PRIOR_MEAN
    return c*length/(_CONFIG['convection_coefficient']+k/length)


@dataclass
class KFGrid:
    """Prior on a (k, f) grid: f = mu + r; ``weights`` sum to one; ``c`` = c_v(k, f) (NaN off-range)."""

    k: np.ndarray
    r: np.ndarray
    weights: np.ndarray
    c: np.ndarray
    mu: float


def kf_grid(mu: float, nk: int = 400, nf: int = 1701, span: float = 7.0,
            r_lo: float = -500.0, r_hi: float = 1200.0) -> KFGrid:
    """Prior weights on the (k, f) grid centred on ``mu``, with f = mu + r.

    For each k, F(k, .) is tabulated on 6,000 heat capacities over +-``span``
    prior SDs and inverted by linear interpolation; the Jacobian |dc_v/df|
    uses the numerical derivative of the table. The untruncated Gaussian
    densities are used (the lower k limit 1e-4 keeps k positive).

    The grid covers only the window f in [mu + r_lo, mu + r_hi], by default
    [mu - 500, mu + 1200] degC, and the weights are renormalized to sum to one
    on it, so the prior mass of F outside the window is dropped
    (``prior_mass_outside_window``). For the fixed references (mu from 817.5
    to 919.5 degC) the dropped mass is below 1e-8. On the Version II grid of
    reference means it grows toward the upper end, where the window cuts into
    the lower tail of F: about 0.1% (1.1e-3) at mu = 1160 degC. The
    prospective EIG U_II is unaffected, since that grid point has quadrature
    weight 6e-5 (all reference means above 1100 degC together 8e-4).
    """
    mk, mc = PRIOR_MEAN
    sk, sc = PRIOR_SCALE
    k = np.linspace(max(mk-span*sk, 1e-4), mk+span*sk, nk)
    dk = k[1]-k[0]
    c_table = np.linspace(max(mc-span*sc, 1.0), mc+span*sc, 6000)
    r = np.linspace(r_lo, r_hi, nf)
    df = r[1]-r[0]
    f = mu+r
    weights = np.zeros((nk, nf))
    c = np.full((nk, nf), np.nan)
    for i, ki in enumerate(k):
        f_table = validation_response(np.full_like(c_table, ki), c_table)
        slope = np.gradient(f_table, c_table)
        # F decreases in c_v, so the table is reversed for interpolation.
        inside = (f >= f_table[-1]) & (f <= f_table[0])
        ci = np.interp(f[inside], f_table[::-1], c_table[::-1])
        jacobian = 1.0/np.abs(np.interp(f[inside], f_table[::-1], slope[::-1]))
        c[i, inside] = ci
        weights[i, inside] = norm.pdf(ki, mk, sk)*norm.pdf(ci, mc, sc)*jacobian*dk*df
    return KFGrid(k=k, r=r, weights=weights/weights.sum(), c=c, mu=float(mu))


def prior_mass_outside_window(mu: float, r_lo: float = -500.0, r_hi: float = 1200.0, nk: int = 400,
                              span: float = 7.0) -> float:
    """Prior probability that F lies outside the window [mu + r_lo, mu + r_hi] of ``kf_grid``.

    Uses the k grid and the c_v table of ``kf_grid``: at each k the window is
    mapped to an interval of c_v (F decreases in c_v) and its Gaussian
    probability is taken from the normal CDF. The result is relative to the
    prior mass inside the +-``span`` SD box that ``kf_grid`` can represent.
    A diagnostic only; it enters no EIG.
    """
    mk, mc = PRIOR_MEAN
    sk, sc = PRIOR_SCALE
    k = np.linspace(max(mk-span*sk, 1e-4), mk+span*sk, nk)
    c_table = np.linspace(max(mc-span*sc, 1.0), mc+span*sc, 6000)
    density_k = norm.pdf(k, mk, sk)
    inside = total = 0.0
    for ki, pk in zip(k, density_k):
        f_table = validation_response(np.full_like(c_table, ki), c_table)
        # Heat capacities at the window ends (clipped to the table).
        c_upper = np.interp(mu+r_lo, f_table[::-1], c_table[::-1])
        c_lower = np.interp(mu+r_hi, f_table[::-1], c_table[::-1])
        inside += pk*(ndtr((c_upper-mc)/sc)-ndtr((c_lower-mc)/sc))
        total += pk*(ndtr((c_table[-1]-mc)/sc)-ndtr((c_table[0]-mc)/sc))
    return float(1.0-inside/total)


def observation_grid(dy: float = Y_STEP):
    """(y grid, spacing, discretized noise kernel) for densities of Y."""
    y = np.arange(Y_LOWER, Y_UPPER, dy)
    step = y[1]-y[0]
    kernel = norm.pdf(np.arange(-KERNEL_HALF_WIDTH, KERNEL_HALF_WIDTH+step/2, step), 0, NOISE_SD)*step
    return y, step, kernel


def _density(means, weights, y, step, kernel):
    """Weighted noise-free means binned on the y grid, convolved with the noise kernel."""
    index = np.clip(((means-y[0])/step).astype(int), 0, len(y)-1)
    histogram = np.bincount(index, weights=weights, minlength=len(y))
    return np.convolve(histogram, kernel, mode='same')


def _entropy(p, step):
    p = p/(p.sum()*step)
    return -np.sum(p*np.log(p+1e-300))*step


def fold(values, r) -> np.ndarray:
    """Merge the columns r and -r: entry d sums the columns at offsets +-d from r = 0."""
    j0 = int(np.argmin(np.abs(r)))
    n = len(r)
    out = np.zeros(max(j0+1, n-j0))
    for d in range(len(out)):
        if j0+d < n:
            out[d] += values[j0+d]
        if d > 0 and j0-d >= 0:
            out[d] += values[j0-d]
    return out


def grid_learning_means(grid: KFGrid, design) -> np.ndarray:
    """G(k, c_v(k, f)) on the (k, f) grid (0 where c_v is undefined; those weights are 0)."""
    length, time = design
    return np.where(np.isnan(grid.c), 0.0,
                    learning_response(grid.k[:, None], np.nan_to_num(grid.c, nan=1.0), length, time))


def eigs(mu: float, design, grid: KFGrid | None = None, dy: float = Y_STEP) -> dict:
    """Exact parameter, predictive and validation EIG (nats) at one design (L, t).

    ``mu`` is the reference mean; ``grid`` (from ``kf_grid(mu)``) may be passed
    to reuse it across designs.
    """
    grid = kf_grid(mu) if grid is None else grid
    y, step, kernel = observation_grid(dy)
    means = grid_learning_means(grid, design)
    W, r = grid.weights, grid.r
    # Density of Y given F = f for each grid column (unnormalized by p(f)).
    M = np.array([_density(means[:, j], W[:, j], y, step, kernel) for j in range(W.shape[1])])
    pf = W.sum(0)
    h_y = _entropy(M.sum(0), step)
    h_noise = 0.5*np.log(2*np.pi*np.e*NOISE_SD**2)
    h_given_f = sum(pf[j]*_entropy(M[j], step) for j in range(len(pf)) if pf[j] > 0)
    # Z depends on |f - mu|: merge the columns r and -r.
    j0 = int(np.argmin(np.abs(r)))
    h_given_z = 0.0
    for d in range(len(r)):
        jp, jm = j0+d, j0-d
        m = (M[jp] if jp < len(r) else 0)+(M[jm] if (jm >= 0 and d > 0) else 0)
        p = (pf[jp] if jp < len(r) else 0)+(pf[jm] if (jm >= 0 and d > 0) else 0)
        if p > 0:
            h_given_z += p*_entropy(m, step)
    return dict(parameter=h_y-h_noise, predictive=h_y-h_given_f, validation=h_y-h_given_z)


def reference_mean_weights(mu_grid, n_validation: int = 30):
    """Quadrature weights of the Version II reference means on ``mu_grid`` (equal steps).

    The density of the sample mean of ``n_validation`` observations is the
    prior pushforward of F (on a wide (k, f) grid centred on the grid mean)
    convolved with N(0, NOISE_SD^2 / n_validation). Returns (weights, mass):
    the weights are renormalized to sum to one, and ``mass`` is the
    probability covered by the grid before renormalization.
    """
    mus = np.asarray(mu_grid, dtype=float)
    centre = float(np.mean(mus))
    grid = kf_grid(centre, nk=400, nf=3401, r_lo=-900.0, r_hi=1500.0)
    f = centre+grid.r
    pf = grid.weights.sum(0)
    sd_mean = NOISE_SD/np.sqrt(n_validation)
    density = np.array([np.sum(pf*norm.pdf(m, f, sd_mean)) for m in mus])
    step = mus[1]-mus[0]
    mass = float(density.sum()*step)
    return density*step/mass, mass


def parameter_grid(n: int = 281, span: float = 6.5):
    """(k, c_v) mesh over +-``span`` prior SDs with normalized untruncated Gaussian prior weights."""
    mk, mc = PRIOR_MEAN
    sk, sc = PRIOR_SCALE
    k = np.linspace(mk-span*sk, mk+span*sk, n)
    c = np.linspace(mc-span*sc, mc+span*sc, n)
    K, C = np.meshgrid(k, c, indexing='ij')
    w = norm.pdf(K, mk, sk)*norm.pdf(C, mc, sc)
    return K, C, w/w.sum()


class PosteriorGrids:
    """Exact posteriors given one learning observation, on grids (Figure: thermal mechanism).

    Parameters: the (k, c_v) mesh of ``parameter_grid`` (``n`` x ``n`` points
    over +-``span`` prior SDs). Discrepancy: the (k, f) grid of ``kf_grid``
    centred on the reference mean ``mu`` (``nk`` x ``nf`` points), folded to
    the density of |F - mu|, which determines the KL discrepancy.
    """

    def __init__(self, mu: float, n: int = 281, span: float = 6.5, nk: int = 200, nf: int = 851):
        self.K, self.C, self.prior_kc = parameter_grid(n, span)
        self.kf = kf_grid(mu, nk=nk, nf=nf)
        self.valid = ~np.isnan(self.kf.c)
        self.prior_z = fold(self.kf.weights.sum(0), self.kf.r)

    def learning_means(self, design):
        """Noise-free learning means on the (k, c_v) mesh and on the (k, f) grid (0 off-range)."""
        length, time = design
        g_kc = learning_response(self.K, self.C, length, time)
        g_kf = np.where(self.valid, learning_response(self.kf.k[:, None], np.nan_to_num(self.kf.c, nan=1.0),
                                                      length, time), 0.0)
        return g_kc, g_kf

    def parameter_posterior(self, g_kc, y):
        """Normalized posterior weights on the (k, c_v) mesh."""
        p = self.prior_kc*norm.pdf(y, g_kc, NOISE_SD)
        return p/p.sum()

    def discrepancy_posterior(self, g_kf, y):
        """Posterior probabilities of |F - mu| on the folded f grid (spacing r[1] - r[0])."""
        p = np.where(self.valid, self.kf.weights*norm.pdf(y, g_kf, NOISE_SD), 0.0)
        p /= p.sum()
        return fold(p.sum(0), self.kf.r)
