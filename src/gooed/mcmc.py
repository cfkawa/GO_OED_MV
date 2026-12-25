"""Posterior sampling for the posterior Monte Carlo estimator.

``sample_posterior`` draws from the learning posterior p(theta | y, xi) for a
batch of hypothetical outcomes y. Each outcome gets four (or more, an even
number) independent chains of an adaptive random-walk Metropolis sampler run
in prior-standardized coordinates u = (theta - prior mean) / prior SD:

* each chain starts from one of ``init_bank`` fresh prior draws, resampled in
  proportion to the likelihood;
* the proposal is N(0, step^2 L L^T); the step starts at 2.38 / sqrt(p) and,
  every 25 warmup iterations, is adapted toward an acceptance rate of 0.234;
* from iteration 50 the proposal covariance L L^T is 0.95 * (running sample
  covariance of the chain) + 0.05 * I;
* adaptation stops after warmup, and only post-warmup draws are kept.

``method='exact'`` instead draws independent samples from the Gaussian
posterior of the linear learning models (linear-Gaussian and
mean-and-variance examples); it is the exact-posterior control.

``sample_prior_rejection`` gives independent posterior draws by prior
rejection sampling (the independent-draw control of the ten-parameter
example), and ``diagnostics`` computes the convergence diagnostics used to
flag outcomes: rank-normalized R-hat (maximum of bulk and folded) on split
chains, and the bulk effective sample size on the unsplit chains.

These support the posterior Monte Carlo estimator (estimator-accuracy table
and its appendix controls). Library module; all outcomes and chains are
advanced together, and a medium-budget design (64 outcomes, 4 chains, 2,048
warmup and 512 retained iterations) takes under a second on one core (1-3 s
with the doubled warmup of the ten-parameter example).
"""
from __future__ import annotations

import time

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm, rankdata


def log_likelihood(model, theta, y, design) -> np.ndarray:
    """Gaussian learning log likelihood log N(y; G(theta, xi), noise_sd^2)."""
    mean = model.learning_mean(np.atleast_2d(theta), design)
    return -.5*((np.asarray(y)-mean)/model.noise_sd)**2 - np.log(model.noise_sd*np.sqrt(2*np.pi))


def _split_rhat(x):
    """Split R-hat of x with shape (chain, draw, component)."""
    m, n, p = x.shape
    if n < 4 or m < 2:
        return np.full(p, np.nan)
    # Splitting each chain in half also detects drift within a chain.
    h = n//2
    x = np.concatenate((x[:, :h], x[:, -h:]), axis=0)
    n = h
    means = x.mean(axis=1)
    w = x.var(axis=1, ddof=1).mean(axis=0)
    b = n*means.var(axis=0, ddof=1)
    return np.sqrt(np.divide((n-1)/n*w+b/n, w, out=np.full(p, np.inf), where=w > 0))


def diagnostics(chains) -> dict:
    """Rank-normalized split R-hat and bulk ESS for chains of shape (chain, draw[, component]).

    R-hat is the larger of the bulk (rank-normalized) and folded
    (rank-normalized |x - median|) values, each computed on chains split in
    half. The bulk ESS is computed on the unsplit chains with Geyer's initial
    positive paired sequence of rank-normalized autocorrelations; each lag's
    autocovariance is averaged over its n - lag products.
    """
    x = np.asarray(chains, float)
    if x.ndim == 2:
        x = x[:, :, None]
    m, n, p = x.shape
    ranked = np.empty_like(x)
    folded = np.empty_like(x)
    for k in range(p):
        r = rankdata(x[:, :, k].ravel()).reshape(m, n)
        ranked[:, :, k] = norm.ppf((r-.375)/(m*n+.25))
        f = np.abs(x[:, :, k]-np.median(x[:, :, k]))
        r = rankdata(f.ravel()).reshape(m, n)
        folded[:, :, k] = norm.ppf((r-.375)/(m*n+.25))
    rhat = np.maximum(_split_rhat(ranked), _split_rhat(folded))
    ess = np.zeros(p)
    for k in range(p):
        a = ranked[:, :, k]
        ac = a-a.mean(axis=1, keepdims=True)
        size = 1 << (2*n-1).bit_length()
        f = np.fft.rfft(ac, n=size, axis=1)
        cov = np.fft.irfft(f*np.conjugate(f), n=size, axis=1)[:, :n]/np.arange(n, 0, -1)
        w = a.var(axis=1, ddof=1).mean()
        b = n*a.mean(axis=1).var(ddof=1)
        vp = (n-1)/n*w+b/n
        if not np.isfinite(vp) or vp <= 0:
            continue
        rho = 1-(w-cov.mean(axis=0))/vp
        rho[0] = 1
        pairs = []
        for lag in range(0, n-1, 2):
            val = rho[lag]+rho[lag+1]
            if val < 0:
                break
            pairs.append(min(val, pairs[-1] if pairs else val))
        tau = max(-1+2*sum(pairs), 1.)
        ess[k] = min(m*n, m*n/tau)
    return {'rhat': rhat.tolist(), 'ess_bulk': ess.tolist(),
            'max_rhat': float(np.max(rhat)), 'min_ess_bulk': float(np.min(ess)),
            'constant_sampled_dimension': bool(np.any(np.ptp(x, axis=(0, 1)) == 0))}


def sample_posterior(model, y, design, rng: np.random.Generator, draws: int = 128,
                     warmup: int = 256, chains: int = 4, method: str = 'mcmc',
                     init_bank: int = 512) -> tuple[np.ndarray, dict]:
    """Posterior draws for each outcome in ``y``.

    Returns ``samples`` with shape (outcome, chain, draw, parameter) and a dict
    with the method, the acceptance rates and per-outcome ``diagnostics``.
    All chains are independent (separate initialization and proposals).
    """
    started = time.perf_counter()
    y = np.atleast_1d(y)
    o = len(y)
    p = model.dim
    if draws < 4 or chains < 4 or chains % 2:
        raise ValueError('Need at least 4 draws and an even number (>= 4) of chains.')
    if method == 'exact':
        if model.name not in {'linear_gaussian', 'mean_variance'}:
            raise ValueError(f'Exact posterior sampling is unavailable for model {model.name!r}.')
        from .exact.linear_gaussian import posterior
        result = []
        for yi in y:
            mean, cov = posterior(model, design, float(yi))
            result.append(rng.multivariate_normal(mean, cov, size=(chains, draws)))
        return np.asarray(result), {'method': 'exact_gaussian', 'seconds': time.perf_counter()-started,
                                    'outcomes': [diagnostics(a) for a in result], 'acceptance': None}
    if method != 'mcmc':
        raise ValueError(method)
    if warmup < 1:
        raise ValueError('A positive warmup is required.')
    center = np.asarray(model.prior_mean)
    scale = np.asarray(model.prior_scale)
    # Initial states: likelihood-weighted resampling of a fresh prior bank,
    # separately for every outcome and chain.
    states = []
    for yi in y:
        initial = []
        for _ in range(chains):
            bank = model.sample_prior(init_bank, rng)
            ll = log_likelihood(model, bank, yi, design)
            prob = np.exp(ll-logsumexp(ll))
            initial.append((bank[rng.choice(init_bank, p=prob)]-center)/scale)
        states.append(initial)
    x = np.asarray(states)
    yy = np.broadcast_to(y[:, None], (o, chains)).ravel()

    def target(xx):
        # Unnormalized log posterior in standardized coordinates. The forward
        # model is evaluated only inside the prior support.
        theta = (center+scale*xx).reshape(-1, p)
        prior = model.log_prior(theta)
        out = np.full(theta.shape[0], -np.inf)
        valid = np.isfinite(prior)
        if valid.any():
            out[valid] = prior[valid]+log_likelihood(model, theta[valid], yy[valid], design)
        return out.reshape(o, chains)

    lp = target(x)
    if not np.isfinite(lp).all():
        raise ValueError('Nonfinite posterior density at the initial states.')
    step = np.full((o, chains), 2.38/np.sqrt(p))
    # Per-chain running mean and scatter (Welford), and the proposal Cholesky
    # factor, which starts at the identity.
    mean = x.copy()
    m2 = np.zeros((o, chains, p, p))
    chol = np.broadcast_to(np.eye(p), (o, chains, p, p)).copy()
    accepted = np.zeros((o, chains))
    block = np.zeros((o, chains))
    samples = np.empty((o, chains, draws, p))
    for it in range(warmup+draws):
        delta = np.einsum('ocij,ocj->oci', chol, rng.normal(size=x.shape))*step[:, :, None]
        prop = x+delta
        newlp = target(prop)
        take = np.log(rng.uniform(size=(o, chains))) < newlp-lp
        x = np.where(take[:, :, None], prop, x)
        lp = np.where(take, newlp, lp)
        if it < warmup:
            block += take
            n = it+2
            d = x-mean
            mean += d/n
            m2 += d[:, :, :, None]*(x-mean)[:, :, None, :]
            if (it+1) % 25 == 0:
                # Diminishing step adaptation toward 0.234 acceptance.
                step *= np.exp(min(.5, 1/np.sqrt((it+1)/25))*(block/25-.234))
                block[:] = 0
                if it+1 >= 50:
                    cov = m2/(n-1)
                    cov = .95*cov+.05*np.eye(p)
                    chol = np.linalg.cholesky(cov)
        else:
            accepted += take
            samples[:, :, it-warmup] = center+scale*x
    meta = {'method': 'adaptive_random_walk_metropolis', 'seconds': time.perf_counter()-started,
            'warmup': warmup, 'draws_per_chain': draws, 'chains': chains,
            'acceptance': (accepted/draws).tolist(),
            'outcomes': [diagnostics(a) for a in samples]}
    return samples, meta


class RejectionBudgetExceeded(RuntimeError):
    """Prior rejection sampling did not complete within its proposal cap."""

    def __init__(self, message, metadata):
        super().__init__(message)
        self.metadata = metadata


def sample_prior_rejection(model, y, design, rng: np.random.Generator, draws: int = 512,
                           chains: int = 4, batch_size: int = 4096,
                           max_proposals: int = 2_000_000) -> tuple[np.ndarray, dict]:
    """Independent posterior draws by rejection from the prior.

    With Gaussian learning noise, the likelihood divided by its maximum is
    exp(-((y - G(theta, xi)) / noise_sd)^2 / 2); accepting prior proposals
    with this probability gives exact posterior draws. ``chains * draws``
    draws are kept per outcome (grouped into "chains" so that the same
    density estimator and diagnostics apply). Every proposal costs one
    learning-model evaluation. If an outcome does not reach the requested
    number within ``max_proposals`` proposals, RejectionBudgetExceeded is raised.
    """
    if (int(draws) != draws or draws < 4 or int(chains) != chains or chains < 4
            or chains % 2 or int(batch_size) != batch_size or batch_size < 1
            or int(max_proposals) != max_proposals or max_proposals < 1):
        raise ValueError('Require >= 4 draws, an even number (>= 4) of chains, and positive integer batch and cap.')
    draws, chains, batch_size, max_proposals = map(int, (draws, chains, batch_size, max_proposals))
    yy = np.atleast_1d(np.asarray(y, dtype=float))
    sigma = float(model.noise_sd)
    if yy.ndim != 1 or not len(yy) or not np.isfinite(yy).all():
        raise ValueError('Outcomes must be a nonempty finite vector.')
    started = time.perf_counter()
    needed = chains*draws
    result = []
    meta = dict(method='prior_rejection', status='running', draws_per_chain=draws, chains=chains,
                max_proposals_per_outcome=max_proposals, batch_size=batch_size,
                rejection=[], outcomes=[], acceptance=[], learning_evaluations=0)
    for outcome, yi in enumerate(yy):
        retained = 0
        proposed = 0
        accepted_total = 0
        pieces = []
        while retained < needed and proposed < max_proposals:
            count = min(batch_size, max_proposals-proposed)
            theta = np.asarray(model.sample_prior(count, rng), dtype=float)
            means = np.asarray(model.learning_mean(theta, design), dtype=float)
            if means.shape != (count,) or not np.isfinite(means).all():
                raise ValueError('The forward model returned invalid means.')
            with np.errstate(over='ignore', divide='ignore'):
                log_accept = -.5*((float(yi)-means)/sigma)**2
                take = np.log(rng.random(count)) < log_accept
            keep = theta[take]
            proposed += count
            accepted_total += len(keep)
            use = min(needed-retained, len(keep))
            if use:
                pieces.append(keep[:use])
                retained += use
        entry = dict(outcome=outcome, observation=float(yi), proposals=proposed,
                     accepted=accepted_total, retained=retained, requested=needed,
                     acceptance=accepted_total/proposed,
                     status='completed' if retained == needed else 'proposal_limit_exceeded')
        meta['rejection'].append(entry)
        meta['acceptance'].append([entry['acceptance']]*chains)
        meta['learning_evaluations'] += proposed
        if retained < needed:
            meta.update(status='failed', failed_outcome=outcome, seconds=time.perf_counter()-started)
            raise RejectionBudgetExceeded(
                f'Outcome {outcome}: retained {retained}/{needed} after {proposed} prior proposals.', meta)
        sample = np.concatenate(pieces).reshape(chains, draws, model.dim)
        result.append(sample)
        meta['outcomes'].append(diagnostics(sample))
    meta.update(status='completed', seconds=time.perf_counter()-started)
    return np.asarray(result), meta
