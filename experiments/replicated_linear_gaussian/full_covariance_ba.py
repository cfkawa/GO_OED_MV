"""BA estimator with full-covariance mixture components, for vector learning observations.

Supports the full-covariance BA results of Section 4.5 ("With full component
covariances, the vector RMSEs fall to ..."). The estimator is the paper's BA
estimator (same normal-score input feature, standardization, network width,
12 components, Adam settings, early stopping and best-epoch checkpoint) except
that each Gaussian component has a full covariance in R^m instead of a
diagonal one.

Each component is parameterized by a lower-triangular factor U of its
precision, Lambda = U U^T, with diagonal 1 / (softplus(.) + 0.001); with zero
off-diagonal entries it reduces exactly to the diagonal family with SD
softplus(.) + 0.001. Weights, means and factors all depend on the input
feature. The off-diagonal outputs are scaled by 1 / sqrt(m) so that training
starts close to the diagonal family. For speed the network is trained in
float32 (the tuning-set checkpoint rule is unchanged) and converted to float64
for every reported evaluation.

Library code for ``run_full_covariance.py``; a fit at the paper's budget takes
on average 42 s at m = 4, 9 min at m = 16 and 1.8 h at m = 64 on one core.
"""
from __future__ import annotations

import math
import time
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from gooed.estimators.variational import QUANTILE_KNOTS, ScoreFeature, Standardizer, as_matrix, torch_threads

_LOG2PI = math.log(2.0*math.pi)


class FullCovarianceMixtureNetwork(nn.Module):
    """Gaussian mixture in R^m with full component covariances whose parameters depend on x."""

    def __init__(self, x_dim: int, y_dim: int, hidden: int, components: int, min_std: float):
        super().__init__()
        m = y_dim
        self.m, self.components, self.min_std = m, components, min_std
        self.n_off = m*(m-1)//2
        # Per component: weight logit, m means, m diagonal entries, m(m-1)/2 off-diagonal entries.
        self.per = 1+2*m+self.n_off
        # Layer order fixes the order of parameter initialization (seeded).
        self.net = nn.Sequential(nn.Linear(x_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, components*self.per))
        rows, cols = torch.tril_indices(m, m, offset=-1)
        self.register_buffer('rows', rows)
        self.register_buffer('cols', cols)

    def parts(self, x: torch.Tensor):
        """Log weights, means, diagonal and strictly lower entries of the precision factors U."""
        m = self.m
        raw = self.net(x).reshape(-1, self.components, self.per)
        log_weight = torch.log_softmax(raw[:, :, 0], dim=1)
        mu = raw[:, :, 1:1+m]
        diag = 1.0/(nn.functional.softplus(raw[:, :, 1+m:1+2*m])+self.min_std)
        off = raw[:, :, 1+2*m:]/math.sqrt(m)
        return log_weight, mu, diag, off

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        log_weight, mu, diag, off = self.parts(x)
        r = y[:, None, :]-mu
        # u = U^T r, with u_j = U_jj r_j + sum_{i>j} U_ij r_i, so that
        # r^T Lambda r = |u|^2 and log det Lambda^(1/2) = sum_j log U_jj.
        u = diag*r
        if self.n_off:
            u = u.index_add(2, self.cols, off*r[:, :, self.rows])
        component = -0.5*(u*u).sum(dim=2)+torch.log(diag).sum(dim=2)-0.5*self.m*_LOG2PI
        return torch.logsumexp(log_weight+component, dim=1)


class FullCovarianceBA:
    """Fitted conditional density q(y | z) with full-covariance components."""

    def __init__(self, feature: ScoreFeature, standardizer: Standardizer,
                 network: FullCovarianceMixtureNetwork, metadata: dict):
        self.feature, self.standardizer, self.network, self.metadata = feature, standardizer, network, metadata
        network.eval()

    def log_prob(self, z, y, batch_size: int = 2048) -> np.ndarray:
        """log q(y_i | z_i), evaluated in float64."""
        x = self.feature(np.asarray(z, float))[:, None]
        y = as_matrix(y, 'y')
        xs = self.standardizer.x(x)
        ys, jac = self.standardizer.y(y)
        out = []
        with torch_threads(self.metadata['threads']), torch.inference_mode():
            for start in range(0, len(xs), batch_size):
                out.append(self.network.log_prob(
                    torch.as_tensor(xs[start:start+batch_size], dtype=torch.float64),
                    torch.as_tensor(ys[start:start+batch_size], dtype=torch.float64)).numpy())
        result = np.concatenate(out)+jac
        if not np.all(np.isfinite(result)):
            raise FloatingPointError('Nonfinite conditional log density.')
        return result


def fit_full_covariance_ba(z_train, y_train, z_tune, y_tune, *, seed: int, quantile_knots: int = QUANTILE_KNOTS,
                           components: int = 12, hidden: int = 32, epochs: int = 400, batch_size: int = 512,
                           lr: float = .002, min_std: float = .001, threads: int = 1, patience: int | None = 60,
                           train_dtype=torch.float32) -> FullCovarianceBA:
    """Fit the full-covariance BA density; defaults are the paper's BA settings."""
    started = time.perf_counter()
    feature = ScoreFeature.fit(np.asarray(z_train, float), quantile_knots)
    x_train = feature(np.asarray(z_train, float))[:, None]
    x_tune = feature(np.asarray(z_tune, float))[:, None]
    y_train, y_tune = as_matrix(y_train, 'y_train'), as_matrix(y_tune, 'y_tune')
    standardizer = Standardizer.fit(x_train, y_train)
    network_settings = dict(x_dim=1, y_dim=y_train.shape[1], hidden=hidden, components=components, min_std=min_std)
    metadata = dict(seed=int(seed), threads=int(threads), network=network_settings,
                    optimization=dict(epochs=epochs, batch_size=batch_size, lr=lr, patience=patience),
                    train_dtype=str(train_dtype))
    with torch_threads(int(threads)), torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        network = FullCovarianceMixtureNetwork(**network_settings).to(train_dtype)
        optimizer = torch.optim.Adam(network.parameters(), lr=lr)
        xx = torch.tensor(standardizer.x(x_train), dtype=train_dtype)
        yy = torch.tensor(standardizer.y(y_train)[0], dtype=train_dtype)
        xt = torch.tensor(standardizer.x(x_tune), dtype=train_dtype)
        yt = torch.tensor(standardizer.y(y_tune)[0], dtype=train_dtype)
        generator = torch.Generator(device='cpu').manual_seed(int(seed)+1)
        best_loss, best_state, best_epoch, history, steps = float('inf'), None, 0, [], 0
        for epoch in range(1, epochs+1):
            network.train()
            permutation = torch.randperm(len(xx), generator=generator)
            total = 0.0
            for start in range(0, len(xx), batch_size):
                idx = permutation[start:start+batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = -network.log_prob(xx[idx], yy[idx]).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite BA fitting loss.')
                loss.backward()
                optimizer.step()
                steps += 1
                total += float(loss.detach())*len(idx)
            network.eval()
            # Tuning loss in blocks of 2,048 rows, accumulated in Python floats.
            with torch.inference_mode():
                tune_loss = sum(-network.log_prob(xt[s:s+2048], yt[s:s+2048]).sum().item()
                                for s in range(0, len(xt), 2048))/len(xt)
            history.append(dict(epoch=epoch, train_nll=total/len(xx), tune_nll=tune_loss))
            if tune_loss < best_loss:
                best_loss, best_state, best_epoch = tune_loss, deepcopy(network.state_dict()), epoch
            if patience is not None and epoch-best_epoch >= patience:
                break
        network.load_state_dict(best_state)
        network = network.double()
    metadata.update(epochs_completed=epoch, optimizer_steps=steps, selected_epoch=best_epoch,
                    best_tune_nll=best_loss, history=history, fit_seconds=time.perf_counter()-started)
    return FullCovarianceBA(feature, standardizer, network, metadata)
