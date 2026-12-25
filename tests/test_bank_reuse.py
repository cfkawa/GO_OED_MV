"""Bank reuse preserves estimator inputs and avoids repeated model calls."""
import numpy as np
import pytest

import run_study
from gooed.discrepancies import discrepancy
from gooed.estimators.posterior_mc import PriorKDECache
from gooed.models import CountedModel, make_model
from gooed.simulation import ForwardPoolCache, forward_pool
from gooed.study import forward_estimates, posterior_estimates


@pytest.mark.parametrize('name', ['linear_gaussian', 'mean_variance', 'thermal', 'ten_dimensional'])
def test_pool_reuses_validation_outputs_and_preserves_every_array(name):
    model = make_model(name)
    counted = CountedModel(model)
    cache = ForwardPoolCache(counted, 17)
    if name == 'thermal':
        designs = [[.002, 9.36], [.05, 357.64]]
    else:
        designs = model.candidate_designs(2)
    for design in designs:
        expected = forward_pool(model, design, 128, 17, 'train')
        got = forward_pool(counted, design, 128, 17, 'train', cache=cache)
        for key in expected:
            np.testing.assert_array_equal(got[key], expected[key])
    assert counted.counts['validation_evaluations'] == cache.validation_evaluations == 128
    assert counted.counts['learning_evaluations'] == 256
    with pytest.raises(ValueError):
        got['theta'][0, 0] = 0.
    # A different reference/metric reuses the validation outputs but not the score.
    reference = model.default_reference + [1., .1]
    changed = forward_pool(counted, designs[0], 128, 17, 'train', reference, 'area', cache=cache)
    np.testing.assert_array_equal(changed['z'], discrepancy(model, got['theta'], reference, 'area'))
    assert counted.counts['validation_evaluations'] == 128
    for n, role in [(64, 'train'), (128, 'tune')]:
        expected = forward_pool(model, designs[0], n, 17, role)
        actual = forward_pool(counted, designs[0], n, 17, role, cache=cache)
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])
    assert counted.counts['validation_evaluations'] == 320
    with pytest.raises(ValueError, match='original model'):
        forward_pool(counted, designs[0], 128, 18, 'train', cache=cache)
    with pytest.raises(ValueError, match='original model'):
        forward_pool(model, designs[0], 128, 17, 'train', cache=cache)
    counted.config['validation_sd'] *= 2
    with pytest.raises(ValueError, match='original model'):
        forward_pool(counted, designs[0], 128, 17, 'train', cache=cache)


def test_prior_kde_key_separates_targets_samples_and_bandwidths():
    prior = np.random.default_rng(9).normal(size=(128, 2))
    cache = PriorKDECache()
    calls = []

    def target(theta):
        calls.append(len(theta))
        return theta[:, 0]**2

    first = cache.get(prior, target, ('reference', 'raw'))
    assert cache.get(prior.copy(), target, ('reference', 'raw')) is first
    assert calls == [128]
    assert cache.get(prior, target, ('another-reference', 'raw')) is not first
    assert cache.get(prior, target, ('reference', 'raw'), 2.) is not first
    assert cache.get(prior, target, ('reference', 'raw'), reflect=False) is not first
    assert cache.get(prior[:64], target, ('reference', 'raw')) is not first
    modified = prior.copy()
    modified[0] += 1
    assert cache.get(modified, target, ('reference', 'raw')) is not first
    assert cache.fit_count == 6


def test_cached_study_preserves_forward_and_posterior_estimates():
    # NumPy scalar overrides are accepted by the public model factory.
    model = make_model('mean_variance', noise_sd=np.float32(.3))
    cfg = dict(n_train=256, n_tune=128, n_eval=256, n_marginal=128,
               n_prior=256, n_outer=4, draws=16, warmup=32, chains=4, init_bank=64)
    forward_cache = ForwardPoolCache(model, 11)
    prior_cache = PriorKDECache()
    for i, design in enumerate([[0.], [1.]]):
        opts = dict(epochs=2, hidden=8, components=2)
        uncached = forward_estimates(model, design, cfg, 11, ba_options=opts, return_arrays=True)
        cached = forward_estimates(model, design, cfg, 11, ba_options=opts, return_arrays=True,
                                   pool_cache=forward_cache)
        for method in ('kernel', 'kernel_mixture', 'ba'):
            assert cached[method]['estimate'] == uncached[method]['estimate']
        for key in uncached['arrays']:
            np.testing.assert_array_equal(cached['arrays'][key], uncached['arrays'][key])
        assert cached['actual_model_evaluations']['validation'] == (640 if i == 0 else 0)
        old = posterior_estimates(model, design, cfg, 11, independent_control=True)
        new = posterior_estimates(model, design, cfg, 11, independent_control=True, prior_cache=prior_cache)
        for sampler in ('mcmc', 'independent'):
            for coord in ('raw', 'sqrt'):
                for key in ('estimate', 'outcome_values', 'unresolved_outcomes', 'score_max_rhat',
                            'score_min_ess_bulk', 'validation_evaluations'):
                    assert new[sampler][coord][key] == old[sampler][coord][key]
        assert prior_cache.fit_count == 2
        # Standalone counts (prior bank plus posterior draws) do not depend on reuse;
        # executed counts drop the prior bank whenever its KDE is reused.
        assert new['mcmc']['raw']['validation_evaluations'] == 512
        assert new['mcmc']['raw']['actual_validation_evaluations'] == (512 if i == 0 else 256)
        assert new['independent']['raw']['validation_evaluations'] == 512
        assert new['independent']['raw']['actual_validation_evaluations'] == 256


def test_driver_shares_banks_between_designs(tmp_path):
    result = run_study.run('mean_variance', [[0.], [1.]], 11, levels=('medium',),
                           controls=[0], output=tmp_path/'cached.json', quick=True)
    first, second = result['rows']
    n = 1024+256+512
    assert first['forward']['actual_model_evaluations']['validation'] == n
    assert second['forward']['actual_model_evaluations']['validation'] == 0
    assert result['shared_banks']['medium'] == dict(validation_evaluations=n, prior_kde_fits=2)
