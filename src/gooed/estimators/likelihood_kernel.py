"""Likelihood-kernel and kernel-mixture estimators of the validation EIG.

Both estimators use forward-simulated pairs (Z, Y) and the reverse form of the
EIG, E[log q(Y | Z) - log r(Y)], where q approximates the conditional density
of the learning observation given the validation discrepancy and r is the
marginal density of Y.

Likelihood kernel. Training pairs are sorted by the rank coordinate of Z
(empirical midranks of the training discrepancies divided by N, linearly
interpolated between them and linearly extrapolated outside). For a query
z, the k training points nearest in this coordinate form a contiguous
window; each gets the Gaussian weight exp(-(2 d / r)^2 / 2), with d its
distance to z and r the largest selected distance. The conditional density
is the weighted mixture of the known learning likelihoods,

    q(y | z) = sum_j w_j N(y; G(theta_j, xi), noise_sd^2),

so only the conditioning variable is smoothed and q is a normalized density
in y.

Marginal. r(y) is the equal-weight mixture of N(y; G(theta_l, xi),
noise_sd^2) over scrambled Sobol prior points theta_l (``ForwardMarginal``);
some scripts use the exact Gaussian marginal instead.

Kernel mixture. q_alpha = (1 - alpha) q + alpha r, which bounds
log(q_alpha / r) below by log(alpha).

Tuning (``tune_kernel``). The number of neighbors k maximizes the mean
tuning log likelihood of q over a grid; alpha then maximizes the mean tuning
log likelihood of q_alpha. The grid can be extended upward when the largest
value is selected. Grids used in the paper:
  estimator-accuracy study:                k in {32, ..., 512};
  objectives, reference grid, linear-Gaussian
  check, replicated observations:          k in {32, ..., 2048};
  ten-parameter wider grid:                k in {128, ..., 8192};
  thermal shifted references, Version II:  k in {128, 512, 2048}, extended to
                                           {4096, 8192} and then to the full bank
                                           while the largest value is selected;
  alpha always in {1e-6, 1e-4, 1e-3, 1e-2, 0.05}.

Learning observations may also be vectors of m replicates with isotropic
noise (means of shape (n, m)); the kernel weights then multiply the
m-dimensional Gaussian likelihoods.

Library module; tuning over five neighbor counts with 65,536 training pairs
and evaluating 16,384 pairs takes about a second on one core, and the cost
grows linearly in k.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp

STUDY_K_GRID = (32, 64, 128, 256, 512)
WIDE_K_GRID = (32, 64, 128, 256, 512, 1024, 2048)
TEN_PARAMETER_K_GRID = (128, 256, 512, 1024, 2048, 4096, 8192)
ADAPTIVE_K_GRID = (128, 512, 2048)
ADAPTIVE_K_EXTENSION = (4096, 8192)
ALPHA_GRID = (1e-6, 1e-4, 1e-3, 1e-2, .05)


def _vector(x, name):
    x = np.asarray(x, dtype=float)
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError(f'{name} must be a nonempty finite scalar vector.')
    return x


def _matrix(x, name):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError(f'{name} must be a nonempty finite (n, m) array.')
    return x


class RankMap:
    """Rank coordinate of the discrepancy, fitted on training discrepancies.

    Maps z to its empirical midrank / N, interpolated linearly between the
    distinct training values and extrapolated linearly (with the end slopes)
    outside them, so the map is strictly increasing and never clips.
    """

    def __init__(self, z_train):
        z = _vector(z_train, 'Training discrepancies')
        self.knots, counts = np.unique(z, return_counts=True)
        # Midranks from cumulative counts of the sorted distinct values.
        self.ranks = (np.cumsum(counts)-.5*counts)/len(z)
        if len(self.knots) < 2:
            raise ValueError('The rank coordinate needs two distinct training discrepancies.')

    def __call__(self, z) -> np.ndarray:
        z = _vector(z, 'Query discrepancies')
        t = np.interp(z, self.knots, self.ranks)
        left, right = z < self.knots[0], z > self.knots[-1]
        t[left] = self.ranks[0]+(z[left]-self.knots[0])*(self.ranks[1]-self.ranks[0])/(self.knots[1]-self.knots[0])
        t[right] = self.ranks[-1]+(z[right]-self.knots[-1])*(self.ranks[-1]-self.ranks[-2])/(self.knots[-1]-self.knots[-2])
        if not np.isfinite(t).all():
            raise FloatingPointError('Nonfinite rank coordinate.')
        return t


class KernelConditional:
    """Likelihood-kernel conditional density q(y | z) with k neighbors.

    ``means_train`` holds G(theta_j, xi) for the training pairs: shape (n,)
    for scalar observations, or (n, m) for m replicate observations with
    independent N(0, noise_sd^2) noise.
    """

    def __init__(self, z_train, means_train, noise_sd: float, k: int):
        z = _vector(z_train, 'Training discrepancies')
        means = np.asarray(means_train, dtype=float)
        self.vector = means.ndim == 2
        means = _matrix(means, 'Forward means') if self.vector else _vector(means, 'Forward means')
        if len(means) != len(z) or len(z) < 2:
            raise ValueError('Need at least two paired discrepancies and forward means.')
        if int(k) != k or not 2 <= k <= len(z):
            raise ValueError('The neighbor count must be an integer between 2 and the bank size.')
        self.noise_sd = float(noise_sd)
        if not np.isfinite(self.noise_sd) or self.noise_sd <= 0:
            raise ValueError('The noise SD must be finite and positive.')
        self.k = int(k)
        self.dim = means.shape[1] if self.vector else 1
        self.rank_map = RankMap(z)
        t = self.rank_map(z)
        # Training points sorted by their rank coordinate; ``order`` maps the
        # sorted position back to the training row.
        self.order = np.argsort(t, kind='stable')
        self.locations = t[self.order]
        self.means = means[self.order].copy()

    def neighbors(self, t):
        """Neighbor windows and normalized log weights for rank coordinates ``t``.

        Returns (index into the sorted training points (len(t), k), log
        weights (len(t), k), window radius). In one dimension the k nearest
        sorted points form a contiguous window; a vectorized binary search
        finds its start, choosing the leftmost window on ties. A window of
        zero radius gets equal weights.
        """
        lo = np.zeros(len(t), dtype=np.int64)
        hi = np.full(len(t), len(self.locations)-self.k, dtype=np.int64)
        while np.any(lo < hi):
            active = lo < hi
            mid = np.where(active, (lo+hi)//2, 0)
            shift = t-self.locations[mid] > self.locations[mid+self.k]-t
            lo = np.where(active & shift, mid+1, lo)
            hi = np.where(active & ~shift, mid, hi)
        index = lo[:, None]+np.arange(self.k)
        distance = np.abs(self.locations[index]-t[:, None])
        radius = distance.max(axis=1)
        positive = radius > 0
        scaled = np.zeros_like(distance)
        # Gaussian weights with SD equal to half the window radius.
        scaled[positive] = 2*distance[positive]/radius[positive, None]
        logweight = -.5*scaled**2
        logweight -= logsumexp(logweight, axis=1)[:, None]
        return index, logweight, radius

    def log_prob(self, z, y, chunk: int | None = None) -> np.ndarray:
        """log q(y_i | z_i) for paired queries.

        ``chunk`` (queries per block) only limits memory; it does not change values.
        """
        if self.vector:
            return self._log_prob_vector(z, y, chunk)
        z, y = _vector(z, 'Query discrepancies'), _vector(y, 'Query observations')
        chunk = 512 if chunk is None else int(chunk)
        if z.shape != y.shape or chunk < 1:
            raise ValueError('Queries must be paired and the chunk size positive.')
        t = self.rank_map(z)
        out = np.empty(len(t))
        normalizer = np.log(self.noise_sd)+.5*np.log(2*np.pi)
        for start in range(0, len(t), chunk):
            end = min(start+chunk, len(t))
            index, weights, _ = self.neighbors(t[start:end])
            residual = (y[start:end, None]-self.means[index])/self.noise_sd
            out[start:end] = logsumexp(weights-.5*residual**2-normalizer, axis=1)
        if not np.isfinite(out).all():
            raise FloatingPointError('Nonfinite conditional density.')
        return out

    def _log_prob_vector(self, z, y, chunk):
        y = _matrix(y, 'Query observations')
        if y.shape[1] != self.dim:
            raise ValueError('Observation dimension does not match the training means.')
        t = self.rank_map(z)
        if len(t) != len(y):
            raise ValueError('Queries must be paired.')
        chunk = max(8, int(2_000_000//(self.k*self.dim))) if chunk is None else int(chunk)
        out = np.empty(len(t))
        normalizer = self.dim*(np.log(self.noise_sd)+.5*np.log(2*np.pi))
        for start in range(0, len(t), chunk):
            end = min(start+chunk, len(t))
            index, weights, _ = self.neighbors(t[start:end])
            residual = (y[start:end, None, :]-self.means[index])/self.noise_sd
            out[start:end] = logsumexp(weights-.5*np.einsum('ijk,ijk->ij', residual, residual)
                                       - normalizer, axis=1)
        if not np.isfinite(out).all():
            raise FloatingPointError('Nonfinite conditional density.')
        return out


class ForwardMarginal:
    """Equal-weight mixture of learning likelihoods, r(y) = mean_l N(y; G(theta_l, xi), noise_sd^2).

    ``means`` has shape (L,) for scalar observations or (L, m) for m
    replicate observations with isotropic noise.
    """

    def __init__(self, means, noise_sd: float):
        means = np.asarray(means, dtype=float)
        self.vector = means.ndim == 2
        self.noise_sd = float(noise_sd)
        if not np.isfinite(self.noise_sd) or self.noise_sd <= 0:
            raise ValueError('The noise SD must be finite and positive.')
        if self.vector:
            self.means = _matrix(means, 'Marginal means')
            self.dim = self.means.shape[1]
            self.mean_sq = np.einsum('ij,ij->i', self.means, self.means)
        else:
            self.means = means.reshape(-1).copy()
            if not len(self.means) or not np.isfinite(self.means).all():
                raise ValueError('Need a nonempty finite vector of forward means.')
            self.dim = 1
            # Equal weights: every entry of log_weights is log(1/L). The
            # normalization steps are redundant but kept, since writing
            # -log(L) instead could change the last bit of the results.
            weights = np.ones(len(self.means))
            weights = weights/weights.max()
            self.log_weights = np.log(weights/weights.sum())

    def log_prob(self, y, chunk: int | None = None) -> np.ndarray:
        """log r(y) for each observation (row)."""
        if self.vector:
            return self._log_prob_vector(y, 2048 if chunk is None else int(chunk))
        chunk = 256 if chunk is None else int(chunk)
        values = np.asarray(y, dtype=float)
        if not np.isfinite(values).all() or chunk < 1:
            raise ValueError('Finite observations and a positive chunk are required.')
        flat = values.reshape(-1)
        result = np.empty(len(flat))
        normalizer = np.log(self.noise_sd)+.5*np.log(2*np.pi)
        for start in range(0, len(flat), chunk):
            residual = (flat[start:start+chunk, None]-self.means)/self.noise_sd
            result[start:start+chunk] = logsumexp(-.5*residual**2-normalizer+self.log_weights, axis=1)
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite marginal density.')
        return result.reshape(values.shape)

    def _log_prob_vector(self, y, chunk):
        y = _matrix(y, 'Observations')
        out = np.empty(len(y))
        normalizer = self.dim*(np.log(self.noise_sd)+.5*np.log(2*np.pi))+np.log(len(self.means))
        for start in range(0, len(y), chunk):
            block = y[start:start+chunk]
            # Squared distances by expansion; the clip removes rounding below zero.
            sq = (np.einsum('ij,ij->i', block, block)[:, None]-2*block@self.means.T
                  + self.mean_sq[None, :])
            out[start:start+chunk] = logsumexp(-.5*np.maximum(sq, 0)/self.noise_sd**2, axis=1)-normalizer
        if not np.isfinite(out).all():
            raise FloatingPointError('Nonfinite marginal density.')
        return out


def mixture_log_prob(log_q, log_marginal, alpha: float) -> np.ndarray:
    """Kernel mixture log((1 - alpha) q + alpha r) from log q and log r."""
    return np.logaddexp(np.log1p(-alpha)+np.asarray(log_q), np.log(alpha)+np.asarray(log_marginal))


@dataclass
class KernelFit:
    """A tuned likelihood kernel (and kernel mixture, if alpha was tuned)."""

    conditional: KernelConditional
    k_trials: list = field(default_factory=list)
    alpha: float | None = None
    alpha_trials: list | None = None
    n_train: int = 0

    @property
    def k(self) -> int:
        return self.conditional.k

    @property
    def k_at_grid_end(self) -> bool:
        """True if the selected k is the largest value tried (tuning not bracketed)."""
        return self.k == max(t['k'] for t in self.k_trials)

    def log_prob(self, z, y) -> np.ndarray:
        """Kernel log q(y | z)."""
        return self.conditional.log_prob(z, y)

    def estimates(self, z, y, log_marginal) -> dict:
        """Per-pair values of the kernel and kernel-mixture estimators.

        Returns ``log_q``, ``kernel`` = log q - log r and, if alpha was tuned,
        ``mixture_log_q`` = log q_alpha and ``kernel_mixture`` = log q_alpha -
        log r. The means of ``kernel`` and ``kernel_mixture`` are the EIG
        estimates.
        """
        log_q = self.conditional.log_prob(z, y)
        out = dict(log_q=log_q, kernel=log_q-log_marginal)
        if self.alpha is not None:
            out['mixture_log_q'] = mixture_log_prob(log_q, log_marginal, self.alpha)
            out['kernel_mixture'] = out['mixture_log_q']-log_marginal
        return out

    def summary(self) -> dict:
        """Selected values and tuning scores, for result files."""
        out = dict(selected_k=self.k, k_trials=self.k_trials, k_at_grid_end=self.k_at_grid_end,
                   n_train=self.n_train)
        if self.alpha is not None:
            out.update(selected_alpha=self.alpha, alpha_trials=self.alpha_trials)
        return out


def tune_kernel(z_train, means_train, z_tune, y_tune, noise_sd: float, *, log_marginal_tune=None,
                k_grid=STUDY_K_GRID, alpha_grid=ALPHA_GRID, k_extension=(),
                extend_to_bank: bool = False) -> KernelFit:
    """Select k (and alpha) by mean tuning log likelihood.

    Every k in ``k_grid`` not larger than the training bank is tried. If the
    largest k tried is selected, the values in ``k_extension`` are tried; if
    ``extend_to_bank`` and the largest is still selected, k = bank size is
    tried. Ties keep the first (smallest) k. If ``log_marginal_tune`` (log r
    at the tuning observations) is given, alpha is then selected from
    ``alpha_grid`` for the kernel mixture.
    """
    n = len(_vector(z_train, 'Training discrepancies'))
    trials = []
    best = None
    best_ll = -np.inf
    best_log_q = None

    def trial(k):
        nonlocal best, best_ll, best_log_q
        if k > n or k in {t['k'] for t in trials}:
            return
        fitted = KernelConditional(z_train, means_train, noise_sd, k)
        log_q = fitted.log_prob(z_tune, y_tune)
        ll = float(log_q.mean())
        trials.append(dict(k=int(k), tuning_log_likelihood=ll))
        if ll > best_ll:
            best, best_ll, best_log_q = fitted, ll, log_q

    for k in k_grid:
        trial(k)
    if best is None:
        raise ValueError('No neighbor count in the grid fits the training bank.')
    if (k_extension or extend_to_bank) and best.k == max(t['k'] for t in trials):
        for k in k_extension:
            trial(k)
        if extend_to_bank and best.k == max(t['k'] for t in trials) and best.k < n:
            trial(n)
    fit = KernelFit(best, trials, n_train=n)
    if log_marginal_tune is not None:
        values = [float(mixture_log_prob(best_log_q, log_marginal_tune, a).mean()) for a in alpha_grid]
        fit.alpha = float(alpha_grid[int(np.argmax(values))])
        fit.alpha_trials = [dict(alpha=float(a), tuning_log_likelihood=v) for a, v in zip(alpha_grid, values)]
    return fit
