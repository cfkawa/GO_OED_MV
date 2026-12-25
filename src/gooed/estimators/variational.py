"""Barber-Agakov (BA) estimator of the validation EIG.

The BA estimator fits a variational conditional density q(y | z) of the
learning observation given the validation discrepancy to forward-simulated
training pairs and evaluates E[log q(Y | Z) - log r(Y)] on independent pairs,
with r the marginal density of Y (a Sobol likelihood mixture or the exact
marginal). No prior or discrepancy-density term enters in this orientation.

Model (the paper's settings, ``BA_OPTIONS``):

* input feature: the empirical normal score of Z, i.e. Phi^{-1} of the
  training empirical CDF at 257 quantile knots, interpolated piecewise
  linearly and extrapolated linearly (``ScoreFeature``); then standardized
  with the training mean and SD;
* output: y standardized with the training mean and SD (the Jacobian is
  added back, so q is a density in the untransformed y);
* network: input -> 32 tanh -> 32 tanh -> a 12-component Gaussian mixture
  with diagonal covariance (weights by softmax, component SD = softplus +
  0.001), in float64 (``MixtureDensityNetwork``);
* training: Adam with learning rate 0.002, minibatches of 512, at most 400
  epochs, stopping after 60 epochs without improvement of the tuning
  negative log likelihood; the epoch with the best tuning value is kept.

Fitting is deterministic for a given seed (torch seed ``seed``, minibatch
order from a generator seeded with ``seed + 1``) on one thread. A fit takes
1-6 s, 4-27 s and 12-92 s at the small, medium and large budgets of the
estimator-accuracy study.

Vector learning observations (m replicates) are supported: y of shape
(n, m) gives a mixture with diagonal covariance in R^m. The building blocks
(``ScoreFeature``, ``Standardizer``, ``MixtureDensityNetwork``,
``torch_threads``) are public so that other mixture families can reuse the
same feature, standardization and training conventions.
"""
from __future__ import annotations

import math
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import ndtri
from torch import nn

BA_OPTIONS = dict(components=12, hidden=32, epochs=400, batch_size=512, lr=.002,
                  min_std=.001, threads=1, patience=60)
"""Network and training settings of the BA estimator in the paper."""

QUANTILE_KNOTS = 257

_LOG2PI = math.log(2.0*math.pi)


def as_matrix(a, name: str = 'array') -> np.ndarray:
    """Float64 array of shape (n, dimension); a vector becomes one column."""
    out = np.asarray(a, dtype=np.float64)
    if out.ndim == 1:
        out = out[:, None]
    if out.ndim != 2 or not out.shape[0] or not out.shape[1]:
        raise ValueError(f'{name} must have shape (n, dimension) with n > 0.')
    if not np.all(np.isfinite(out)):
        raise ValueError(f'{name} contains nonfinite values.')
    return out


def _vector(values, name):
    values = np.asarray(values, dtype=float)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
        raise ValueError(f'{name} must be a nonempty finite scalar vector.')
    return values


@contextmanager
def torch_threads(threads: int):
    """Run a block with ``threads`` torch threads, restoring the previous setting."""
    previous = torch.get_num_threads()
    if previous != threads:
        torch.set_num_threads(threads)
    try:
        yield
    finally:
        if previous != threads:
            torch.set_num_threads(previous)


@dataclass
class ScoreFeature:
    """Empirical normal-score input feature, fitted on training discrepancies.

    The feature is Phi^{-1}(eps + (1 - 2 eps) p) at the training quantiles of
    levels p = linspace(0, 1, K) (eps = 0.5 / N); repeated quantiles share the
    average value. Between knots the map is linear; outside it is extended
    with the end slopes, so unseen values are never clipped together.
    """

    knots: np.ndarray
    values: np.ndarray

    @classmethod
    def fit(cls, z, quantile_knots: int = QUANTILE_KNOTS) -> 'ScoreFeature':
        z = _vector(z, 'Training discrepancies')
        if np.ptp(z) == 0:
            raise ValueError('Constant training discrepancy.')
        if int(quantile_knots) != quantile_knots or quantile_knots < 2:
            raise ValueError('At least two quantile knots are required.')
        probability = np.linspace(0., 1., min(int(quantile_knots), len(z)))
        knots = np.quantile(z, probability)
        eps = .5/len(z)
        values = ndtri(eps+(1-2*eps)*probability)
        unique, starts, counts = np.unique(knots, return_index=True, return_counts=True)
        values = np.array([values[start:start+count].mean() for start, count in zip(starts, counts)])
        if len(unique) < 2 or np.any(np.diff(values) <= 0):
            raise ValueError('The input feature has fewer than two distinct knots.')
        return cls(unique, values)

    def __call__(self, z) -> np.ndarray:
        z = _vector(z, 'Discrepancies')
        result = np.interp(z, self.knots, self.values)
        left, right = z < self.knots[0], z > self.knots[-1]
        result[left] = self.values[0]+(z[left]-self.knots[0])*(self.values[1]-self.values[0])/(self.knots[1]-self.knots[0])
        result[right] = self.values[-1]+(z[right]-self.knots[-1])*(self.values[-1]-self.values[-2])/(self.knots[-1]-self.knots[-2])
        if not np.all(np.isfinite(result)):
            raise FloatingPointError('Nonfinite input feature.')
        return result


@dataclass
class Standardizer:
    """Affine standardization of inputs x and outputs y with training means and SDs."""

    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: np.ndarray
    y_scale: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray) -> 'Standardizer':
        xm, ym = x.mean(axis=0), y.mean(axis=0)
        xs, ys = x.std(axis=0), y.std(axis=0)
        if np.any(ys == 0):
            raise ValueError('Constant training output.')
        xs = np.where(xs == 0, 1.0, xs)
        return cls(xm, xs, ym, ys)

    def x(self, values: np.ndarray) -> np.ndarray:
        return (values-self.x_mean)/self.x_scale

    def y(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Standardized outputs and the log Jacobian of the map, per row."""
        u = (values-self.y_mean)/self.y_scale
        return u, np.full(len(u), -np.log(self.y_scale).sum())


class MixtureDensityNetwork(nn.Module):
    """Gaussian mixture with diagonal covariance whose parameters depend on x."""

    def __init__(self, x_dim: int, y_dim: int, hidden: int, components: int, min_std: float):
        super().__init__()
        self.y_dim, self.components, self.min_std = y_dim, components, min_std
        # Layer order fixes the order of parameter initialization (seeded).
        self.net = nn.Sequential(nn.Linear(x_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, components*(1+2*y_dim)))

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        raw = self.net(x).reshape(-1, self.components, 1+2*self.y_dim)
        log_weight = torch.log_softmax(raw[:, :, 0], dim=1)
        mu = raw[:, :, 1:1+self.y_dim]
        std = nn.functional.softplus(raw[:, :, 1+self.y_dim:])+self.min_std
        residual = (y[:, None, :]-mu)/std
        component_logp = (-0.5*(residual*residual+_LOG2PI)-torch.log(std)).sum(dim=2)
        return torch.logsumexp(log_weight+component_logp, dim=1)


class MixtureDensity:
    """A fitted conditional density q(y | x) in the untransformed y coordinates."""

    def __init__(self, standardizer: Standardizer, network: MixtureDensityNetwork, metadata: dict):
        self.standardizer, self.network, self.metadata = standardizer, network, metadata
        network.eval()

    def log_prob(self, x, y, batch_size: int = 8192) -> np.ndarray:
        x, y = as_matrix(x, 'x'), as_matrix(y, 'y')
        if len(x) != len(y):
            raise ValueError('x and y have different sample counts.')
        xs = self.standardizer.x(x)
        ys, jac = self.standardizer.y(y)
        chunks = []
        with torch_threads(self.metadata['threads']), torch.inference_mode():
            for start in range(0, len(xs), batch_size):
                xx = torch.as_tensor(xs[start:start+batch_size], dtype=torch.float64)
                yy = torch.as_tensor(ys[start:start+batch_size], dtype=torch.float64)
                chunks.append(self.network.log_prob(xx, yy).cpu().numpy())
        result = np.concatenate(chunks)+jac
        if not np.all(np.isfinite(result)):
            raise FloatingPointError('Nonfinite conditional log density.')
        return result


def fit_mixture_density(x_train, y_train, x_tune, y_tune, *, seed: int, components: int = 12,
                        hidden: int = 32, epochs: int = 400, batch_size: int = 512,
                        lr: float = .002, min_std: float = .001, threads: int = 1,
                        patience: int | None = 60) -> MixtureDensity:
    """Fit q(y | x) by maximum likelihood with tuning-set checkpoint selection.

    Adam minimizes the training negative log likelihood over minibatches;
    after each epoch the tuning negative log likelihood is computed, the best
    epoch's weights are kept, and training stops after ``patience`` epochs
    without improvement (``None`` runs all epochs). Defaults are the paper's
    settings.
    """
    started = time.perf_counter()
    x_train, y_train = as_matrix(x_train, 'x_train'), as_matrix(y_train, 'y_train')
    x_tune, y_tune = as_matrix(x_tune, 'x_tune'), as_matrix(y_tune, 'y_tune')
    if len(x_train) != len(y_train) or len(x_tune) != len(y_tune):
        raise ValueError('Inputs and outputs must have matching sample counts.')
    if x_train.shape[1] != x_tune.shape[1] or y_train.shape[1] != y_tune.shape[1]:
        raise ValueError('Training and tuning dimensions differ.')
    if np.shares_memory(x_train, x_tune) or np.shares_memory(y_train, y_tune):
        raise ValueError('Training and tuning arrays share memory; supply independent pools.')
    if patience is not None and (int(patience) != patience or patience < 1):
        raise ValueError('patience must be a positive integer or None.')
    standardizer = Standardizer.fit(x_train, y_train)
    xs, ys = standardizer.x(x_train), standardizer.y(y_train)[0]
    network_settings = {'x_dim': xs.shape[1], 'y_dim': ys.shape[1], 'hidden': int(hidden),
                        'components': int(components), 'min_std': float(min_std)}
    metadata = {'seed': int(seed), 'n_train': len(x_train), 'n_tune': len(x_tune),
                'threads': int(threads), 'torch_version': str(torch.__version__),
                'network': network_settings,
                'optimization': {'epochs': int(epochs), 'batch_size': int(batch_size),
                                 'lr': float(lr), 'patience': patience, 'optimizer': 'Adam'}}
    with torch_threads(int(threads)), torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        network = MixtureDensityNetwork(**network_settings).double()
        optimizer = torch.optim.Adam(network.parameters(), lr=lr)
        xx, yy = torch.tensor(xs, dtype=torch.float64), torch.tensor(ys, dtype=torch.float64)
        xt = torch.tensor(standardizer.x(x_tune), dtype=torch.float64)
        yt = torch.tensor(standardizer.y(y_tune)[0], dtype=torch.float64)
        generator = torch.Generator(device='cpu').manual_seed(int(seed)+1)
        best_loss, best_state, best_epoch = float('inf'), None, 0
        history = []
        steps = 0
        for epoch in range(1, epochs+1):
            network.train()
            permutation = torch.randperm(len(xx), generator=generator)
            total = 0.0
            for start in range(0, len(xx), batch_size):
                idx = permutation[start:start+batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = -network.log_prob(xx[idx], yy[idx]).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss.')
                loss.backward()
                optimizer.step()
                steps += 1
                total += float(loss.detach())*len(idx)
            network.eval()
            with torch.inference_mode():
                tune_loss = float(-network.log_prob(xt, yt).mean())
            if not np.isfinite(tune_loss):
                raise FloatingPointError('Nonfinite tuning loss.')
            # Losses are in standardized y coordinates.
            history.append({'epoch': epoch, 'train_nll': total/len(xx), 'tune_nll': tune_loss})
            if tune_loss < best_loss:
                best_loss, best_state, best_epoch = tune_loss, deepcopy(network.state_dict()), epoch
            if patience is not None and epoch-best_epoch >= patience:
                break
        network.load_state_dict(best_state)
    metadata.update({'epochs_completed': epoch, 'optimizer_steps': steps,
                     'selected_epoch': best_epoch, 'history': history,
                     'fit_seconds': time.perf_counter()-started})
    fitted = MixtureDensity(standardizer, network, metadata)
    metadata['tune_mean_log_density'] = float(fitted.log_prob(x_tune, y_tune).mean())
    return fitted


class BAFit:
    """Fitted BA conditional density q(y | z) = density(y | feature(z))."""

    def __init__(self, feature: ScoreFeature, density: MixtureDensity):
        self.feature, self.density = feature, density
        self.metadata = density.metadata

    def log_prob(self, z, y) -> np.ndarray:
        """log q(y_i | z_i); y may be scalar (n,) or vector (n, m) observations."""
        z, y = _vector(z, 'Discrepancies'), as_matrix(y, 'Observations')
        if len(z) != len(y):
            raise ValueError('Discrepancies and observations must be paired.')
        # The input feature needs no Jacobian: q is a density in y only.
        return self.density.log_prob(self.feature(z)[:, None], y)

    def summary(self) -> dict:
        """Compact training record for result files."""
        keys = ('seed', 'n_train', 'n_tune', 'epochs_completed', 'selected_epoch',
                'optimizer_steps', 'tune_mean_log_density', 'fit_seconds')
        return {key: self.metadata[key] for key in keys}


def fit_ba(z_train, y_train, z_tune, y_tune, *, seed: int, quantile_knots: int = QUANTILE_KNOTS,
           **options) -> BAFit:
    """Fit the BA conditional density from training and tuning (Z, Y) pairs.

    The input feature and all standardizations use the training pairs only;
    the tuning pairs select the checkpoint. ``options`` are passed to
    ``fit_mixture_density`` (defaults: ``BA_OPTIONS``).
    """
    z_train, z_tune = _vector(z_train, 'Training discrepancies'), _vector(z_tune, 'Tuning discrepancies')
    y_train, y_tune = as_matrix(y_train, 'Training observations'), as_matrix(y_tune, 'Tuning observations')
    if len(z_train) != len(y_train) or len(z_tune) != len(y_tune):
        raise ValueError('Pairs have mismatched counts.')
    feature = ScoreFeature.fit(z_train, quantile_knots)
    density = fit_mixture_density(feature(z_train)[:, None], y_train, feature(z_tune)[:, None], y_tune,
                                  seed=seed, **options)
    return BAFit(feature, density)
