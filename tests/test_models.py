"""Models, discrepancies, named streams and forward pools."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from gooed.discrepancies import discrepancy, gaussian_area, gaussian_kl, gaussian_ks
from gooed.models import EXAMPLES, CountedModel, make_model
from gooed.rng import derived_seed, named_rng
from gooed.simulation import forward_pool, sobol_prior_bank


def test_named_streams_are_stable_and_key_sensitive():
    # Regression values: these streams determine every pool in the paper.
    np.testing.assert_allclose(named_rng(3518279, 'mean_variance', 'train', 'theta').normal(size=3),
                               [0.4470775, -2.02046643, 0.37581551], rtol=0, atol=5e-9)
    assert derived_seed(3518279, 'mean_variance', 'marginal') == 2048470393
    a = named_rng(1, 'x', 1).normal(size=4)
    assert np.array_equal(a, named_rng(1, 'x', 1).normal(size=4))
    assert not np.array_equal(a, named_rng(1, 'x', 1.0).normal(size=4))
    assert not np.array_equal(a, named_rng(2, 'x', 1).normal(size=4))


@pytest.mark.parametrize('name', EXAMPLES)
def test_shapes_and_support(name):
    model = make_model(name)
    rng = np.random.default_rng(15)
    theta = model.sample_prior(64, rng)
    design = model.nominal_design() if name != 'thermal' else np.array([.01, 65.74])
    assert theta.shape == (64, model.dim)
    assert np.isfinite(model.log_prior(theta)).all()
    assert model.learning_mean(theta, design).shape == (64,)
    mean, sd = model.validation_stats(theta)
    assert mean.shape == sd.shape == (64,)
    for metric in ('kl', 'area', 'ks', 'signed'):
        assert np.isfinite(discrepancy(model, theta, model.default_reference, metric)).all()


def test_example_constants():
    thermal = make_model('thermal')
    np.testing.assert_allclose(thermal.default_reference, [869.4775968, 10.], atol=1e-6)
    # At t = 0 the cooling slab is at its initial temperature.
    assert thermal.learning_mean([.05, 4e5], [.02, 0.])[0] == pytest.approx(860.)
    assert np.isneginf(thermal.log_prior([-.1, 4e5])[0])
    ten = make_model('ten_dimensional')
    assert ten.prior_mean[0] == pytest.approx(1.2888848734720124, abs=1e-15)
    assert ten.default_reference[0] == pytest.approx(6.663378258299055, abs=1e-12)
    np.testing.assert_allclose(make_model('mean_variance').candidate_designs(9)[:, 0], np.linspace(0, np.pi/2, 9))


def test_truncated_prior_density_normalized():
    model = make_model('thermal')
    k = np.linspace(1e-6, .12, 801)
    c = np.linspace(1e-6, 6e5, 801)
    kk, cc = np.meshgrid(k, c, indexing='ij')
    density = np.exp(model.log_prior(np.column_stack((kk.ravel(), cc.ravel())))).reshape(kk.shape)
    assert np.trapezoid(np.trapezoid(density, c, axis=1), k) == pytest.approx(1., abs=1e-3)


@pytest.mark.parametrize('r,s,m,t', [(0., 1., 2., .4), (5., 2., -1., 3.), (0., 1., 0., 2.), (0., 1., 2., 1.)])
def test_gaussian_discrepancies_against_integrals(r, s, m, t):
    lo, hi = min(r-12*s, m-12*t), max(r+12*s, m+12*t)
    area = quad(lambda x: abs(norm.cdf(x, r, s)-norm.cdf(x, m, t)), lo, hi, epsabs=1e-10, points=[r, m])[0]
    assert float(gaussian_area(r, s, m, t)) == pytest.approx(area, abs=1e-7)
    grid = np.linspace(lo, hi, 400001)
    assert float(gaussian_ks(r, s, m, t)) == pytest.approx(np.max(np.abs(norm.cdf(grid, r, s)-norm.cdf(grid, m, t))), abs=1e-7)
    expected = np.log(t/s)+(s*s+(r-m)**2)/(2*t*t)-.5
    assert float(gaussian_kl(r, s, m, t)) == pytest.approx(expected, abs=1e-12)


def test_counted_model():
    model = CountedModel(make_model('mean_variance'))
    theta = model.sample_prior(10, np.random.default_rng(0))
    model.learning_mean(theta, [.3])
    discrepancy(model, theta, model.default_reference)
    assert model.counts == dict(prior_draws=10, learning_evaluations=10, validation_evaluations=10,
                                prior_density_evaluations=0)


def test_pools_use_common_random_numbers_and_nest():
    model = make_model('mean_variance')
    a = forward_pool(model, [0.], 200, 7, 'train')
    b = forward_pool(model, [1.], 200, 7, 'train')
    c = forward_pool(model, [1.], 50, 7, 'train')
    assert np.array_equal(a['theta'], b['theta']) and np.array_equal(a['noise'], b['noise'])
    assert np.array_equal(a['z'], b['z'])
    for key in ('theta', 'y', 'z', 'noise'):
        assert np.array_equal(b[key][:50], c[key])
    np.testing.assert_allclose(b['y'], b['means']+.3*b['noise'])
    bank = sobol_prior_bank(make_model('thermal'), 256, 12345)
    assert bank.shape == (256, 2) and np.all(bank > 0)
