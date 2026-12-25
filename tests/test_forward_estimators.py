"""Likelihood kernel, kernel mixture, marginal, BA and the cells of the estimator comparison."""
import numpy as np
import pytest

from gooed.estimators.likelihood_kernel import (ForwardMarginal, KernelConditional, RankMap,
                                                mixture_log_prob, tune_kernel)
from gooed.estimators.variational import ScoreFeature, fit_ba
from gooed.exact import linear_gaussian as lg
from gooed.models import make_model
from gooed.simulation import forward_pool
from gooed import study


def _pairs(n, seed, design=.5, role='train'):
    return forward_pool(make_model('linear_gaussian'), [design], n, seed, role)


def test_rank_map_midranks_and_linear_extrapolation():
    rank = RankMap([3., 1., 2., 2.])
    np.testing.assert_allclose(rank([1., 2., 3.]), [.125, .5, .875])
    np.testing.assert_allclose(rank([0., 4.]), [.125-.375, .875+.375])
    assert np.all(np.diff(rank(np.linspace(-5, 5, 101))) > 0)


def test_kernel_window_is_the_k_nearest_and_density_is_normalized():
    pairs = _pairs(500, 1)
    kernel = KernelConditional(pairs['z'], pairs['means'], .3, k=40)
    t = kernel.rank_map(np.array([.02, .7, 3.]))
    index, logw, radius = kernel.neighbors(t)
    for i in range(len(t)):
        distance = np.abs(kernel.locations-t[i])
        assert np.sort(distance[index[i]]).max() <= np.sort(distance)[39]+1e-15
    np.testing.assert_allclose(np.exp(logw).sum(axis=1), 1.)
    y = np.linspace(-4, 4, 4001)
    density = np.exp(kernel.log_prob(np.full(len(y), .7), y))
    assert np.trapezoid(density, y) == pytest.approx(1., abs=1e-6)


def test_vector_kernel_with_one_replicate_matches_scalar():
    pairs = _pairs(800, 2)
    scalar = KernelConditional(pairs['z'], pairs['means'], .3, k=64)
    vector = KernelConditional(pairs['z'], pairs['means'][:, None], .3, k=64)
    query = _pairs(300, 3, role='evaluation')
    np.testing.assert_allclose(vector.log_prob(query['z'], query['y'][:, None]),
                               scalar.log_prob(query['z'], query['y']), rtol=0, atol=1e-12)
    means = np.random.default_rng(4).normal(size=256)
    np.testing.assert_allclose(ForwardMarginal(means[:, None], .3).log_prob(query['y'][:, None]),
                               ForwardMarginal(means, .3).log_prob(query['y']), rtol=0, atol=1e-10)


def test_tuning_and_mixture_bound():
    train, tune, evaluation = _pairs(4096, 5), _pairs(1024, 5, role='tune'), _pairs(4096, 5, role='evaluation')
    model = make_model('linear_gaussian')
    marginal = ForwardMarginal(model.learning_mean(model.sample_prior(1024, np.random.default_rng(6)), [.5]), .3)
    fit = tune_kernel(train['z'], train['means'], tune['z'], tune['y'], .3,
                      log_marginal_tune=marginal.log_prob(tune['y']), k_grid=(32, 64, 128))
    assert fit.k in (32, 64, 128) and [t['k'] for t in fit.k_trials] == [32, 64, 128]
    best = max(fit.k_trials, key=lambda t: t['tuning_log_likelihood'])
    assert best['k'] == fit.k
    log_r = marginal.log_prob(evaluation['y'])
    values = fit.estimates(evaluation['z'], evaluation['y'], log_r)
    assert np.all(values['kernel_mixture'] >= np.log(fit.alpha)-1e-12)
    np.testing.assert_allclose(values['mixture_log_q'], mixture_log_prob(values['log_q'], log_r, fit.alpha))
    # The KL-discrepancy EIG at xi = 0.5 is about 0.68; the kernel estimate is close.
    assert values['kernel'].mean() == pytest.approx(lg.kl_eig(model, [.5]), abs=.05)


def test_tuning_extends_when_the_largest_k_is_selected():
    rng = np.random.default_rng(7)
    # Observation independent of the discrepancy: the largest k always wins.
    z, means = rng.gamma(1., 1., 3000), rng.normal(size=3000)
    fit = tune_kernel(z, means, rng.gamma(1., 1., 512), rng.normal(size=512)*1.05, .3,
                      k_grid=(128, 512), k_extension=(1024, 4096), extend_to_bank=True)
    assert [t['k'] for t in fit.k_trials] == [128, 512, 1024, 3000] and fit.k == 3000
    assert fit.alpha is None


def test_score_feature_is_monotone_and_extrapolates():
    z = np.random.default_rng(8).exponential(size=1000)
    feature = ScoreFeature.fit(z)
    assert len(feature.knots) == 257
    values = feature(np.linspace(-1, 20, 500))
    assert np.all(np.diff(values) > 0)
    assert feature(np.array([np.median(z)]))[0] == pytest.approx(0., abs=.02)


def test_ba_is_deterministic_and_normalized():
    train, tune = _pairs(1024, 9), _pairs(512, 9, role='tune')
    options = dict(epochs=5, patience=None)
    a = fit_ba(train['z'], train['y'], tune['z'], tune['y'], seed=3, **options)
    b = fit_ba(train['z'], train['y'], tune['z'], tune['y'], seed=3, **options)
    y = np.linspace(-6, 6, 6001)
    za = np.full(len(y), .4)
    np.testing.assert_array_equal(a.log_prob(za, y), b.log_prob(za, y))
    assert np.trapezoid(np.exp(a.log_prob(za, y)), y) == pytest.approx(1., abs=1e-4)
    assert a.metadata['epochs_completed'] == 5 and len(a.metadata['history']) == 5
    # Vector observations.
    noise = np.random.default_rng(10).normal(size=(1536, 3))*.3
    yv = np.r_[train['means'], tune['means']][:, None]+noise
    v = fit_ba(train['z'], yv[:1024], tune['z'], yv[1024:], seed=3, epochs=2)
    assert v.log_prob(train['z'][:7], yv[:7]).shape == (7,)


def test_study_cells_are_reproducible_and_run_the_control():
    tiny = dict(n_train=512, n_tune=256, n_eval=512, n_marginal=256, n_prior=512, n_outer=4,
                draws=16, warmup=32, chains=4, init_bank=64)
    model = make_model('mean_variance')
    design = model.candidate_designs(9)[0]
    options = dict(epochs=3, patience=None, components=2, hidden=8)
    first, second = (study.forward_estimates(model, design, tiny, 11, ba_options=options) for _ in range(2))
    assert set(first) >= {'kernel', 'kernel_mixture', 'ba', 'marginal_seed'}
    for method in ('kernel', 'kernel_mixture', 'ba'):
        assert first[method]['estimate'] == second[method]['estimate']
    # Independent-draw control (exact Gaussian posterior for this example).
    first, second = (study.posterior_estimates(model, design, tiny, 11, independent_control=True)
                     for _ in range(2))
    assert set(first) >= {'mcmc', 'independent'}
    for sampler in ('mcmc', 'independent'):
        for coordinate in ('raw', 'sqrt'):
            assert len(first[sampler][coordinate]['outcome_values']) == tiny['n_outer']
            assert first[sampler][coordinate]['estimate'] == second[sampler][coordinate]['estimate']
    # The ten-parameter example doubles the warmup.
    assert study.level_settings('ten_dimensional', 'medium')['warmup'] == 2*study.LEVELS['medium']['warmup']
