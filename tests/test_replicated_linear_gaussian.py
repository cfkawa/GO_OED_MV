"""Helpers of the replicated linear-Gaussian example (Section 4.5, vector learning observations):
the full-covariance mixture density, the equicorrelated Gaussian density and the vector kernel."""
import math

import numpy as np
import pytest
import torch
from scipy.stats import multivariate_normal

from gooed.estimators.likelihood_kernel import ForwardMarginal, KernelConditional
from gooed.estimators.variational import MixtureDensityNetwork

from replicated_setup import log_normal_equicorrelated
from full_covariance_ba import FullCovarianceMixtureNetwork


@pytest.mark.parametrize('m', [1, 3, 8])
def test_full_covariance_density_matches_dense_normal(m):
    torch.manual_seed(0)
    net = FullCovarianceMixtureNetwork(1, m, 16, 3, 1e-3).double()
    with torch.no_grad():
        net.net[-1].bias.normal_(0, 1.0)
        x = torch.randn(50, 1, dtype=torch.float64)
        y = torch.randn(50, m, dtype=torch.float64)*2
        got = net.log_prob(x, y)
        log_weight, mu, diag, off = net.parts(x)
        # Precision factors U (lower triangular), precision U U^T.
        U = torch.zeros(50, 3, m, m, dtype=torch.float64)
        idx = torch.arange(m)
        U[:, :, idx, idx] = diag
        U[:, :, net.rows, net.cols] = off
        dist = torch.distributions.MultivariateNormal(mu, precision_matrix=U @ U.transpose(-1, -2))
        want = torch.logsumexp(log_weight+dist.log_prob(y[:, None, :]), dim=1)
    assert float((got-want).abs().max()) <= 1e-10
    if m <= 3:
        # Normalization in y at one input, by importance sampling from N(0, 4^2 I).
        n = 200000
        g = torch.randn(n, m, dtype=torch.float64)*4
        log_proposal = -0.5*(g/4).pow(2).sum(1)-m*math.log(4)-0.5*m*math.log(2*math.pi)
        with torch.no_grad():
            total = float(torch.exp(net.log_prob(x[:1].repeat(n, 1), g)-log_proposal).mean())
        assert total == pytest.approx(1., abs=.03)


def test_full_covariance_with_zero_off_diagonals_is_the_diagonal_mixture():
    torch.manual_seed(1)
    m = 4
    full = FullCovarianceMixtureNetwork(1, m, 8, 2, 1e-3).double()
    diagonal = MixtureDensityNetwork(1, m, 8, 2, 1e-3).double()
    with torch.no_grad():
        diagonal.net[0].load_state_dict(full.net[0].state_dict())
        diagonal.net[2].load_state_dict(full.net[2].state_dict())
        W, b = full.net[4].weight.view(2, full.per, 8), full.net[4].bias.view(2, full.per)
        W[:, 1+2*m:] = 0
        b[:, 1+2*m:] = 0
        diagonal.net[4].weight.copy_(W[:, :1+2*m].reshape(-1, 8))
        diagonal.net[4].bias.copy_(b[:, :1+2*m].reshape(-1))
        x = torch.randn(20, 1, dtype=torch.float64)
        y = torch.randn(20, m, dtype=torch.float64)
        difference = float((full.log_prob(x, y)-diagonal.log_prob(x, y)).abs().max())
    assert difference <= 1e-12


def test_equicorrelated_density_matches_scipy():
    rng = np.random.default_rng(0)
    c, sd, m = .7, .3, 16
    r = rng.normal(size=(200, m))
    reference = multivariate_normal(np.zeros(m), c*np.ones((m, m))+sd**2*np.eye(m)).logpdf(r)
    np.testing.assert_allclose(log_normal_equicorrelated(r, c, sd), reference, rtol=0, atol=1e-10)


def test_vector_kernel_and_marginal_match_brute_force():
    rng = np.random.default_rng(0)
    z, zq = rng.gamma(1.5, size=3000), rng.gamma(1.5, size=500)
    M, Y = rng.normal(size=(3000, 5)), rng.normal(size=(500, 5))
    kernel = KernelConditional(z, M, .3, 64)
    index, log_weights, _ = kernel.neighbors(kernel.rank_map(zq))
    noise = multivariate_normal(np.zeros(5), .09*np.eye(5))
    brute = np.array([np.logaddexp.reduce(log_weights[i]+noise.logpdf(Y[i]-kernel.means[index[i]]))
                      for i in range(500)])
    np.testing.assert_allclose(kernel.log_prob(zq, Y), brute, rtol=0, atol=1e-10)
    brute = np.array([np.logaddexp.reduce(noise.logpdf(Y[i]-M))-np.log(3000) for i in range(50)])
    np.testing.assert_allclose(ForwardMarginal(M, .3).log_prob(Y[:50]), brute, rtol=0, atol=1e-10)
