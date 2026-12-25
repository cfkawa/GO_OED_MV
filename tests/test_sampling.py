"""KDE, posterior sampling, diagnostics and the posterior Monte Carlo estimator."""
import numpy as np
import pytest

from gooed.discrepancies import discrepancy
from gooed.estimators.posterior_mc import posterior_bank, posterior_mc_estimate
from gooed.exact import linear_gaussian as lg
from gooed.kde import GaussianKDE
from gooed.mcmc import (RejectionBudgetExceeded, diagnostics, sample_posterior,
                        sample_prior_rejection)
from gooed.models import make_model


def test_reflected_kde_is_normalized_and_tails_are_finite():
    sample = np.random.default_rng(1).gamma(.7, 2., 2000)
    kde = GaussianKDE(sample, reflect=True)
    x = np.linspace(0, 60, 60001)
    assert np.trapezoid(np.exp(kde.logpdf(x)), x) == pytest.approx(1., abs=2e-3)
    far = kde.logpdf(np.array([500., 5000.]))
    assert np.isfinite(far).all() and kde.last_fallback_count == 2 and far[1] < far[0]
    assert np.isneginf(kde.logpdf(np.array([-1.]))[0])
    # Scott bandwidth; bandwidth_factor multiplies Scott's factor.
    assert kde.chol[0, 0] == pytest.approx(np.std(sample, ddof=1)*2000**(-1/5))
    assert GaussianKDE(sample, bandwidth_factor=2.).chol[0, 0] == pytest.approx(2*kde.chol[0, 0])


def test_diagnostics_on_independent_chains():
    rng = np.random.default_rng(2)
    d = diagnostics(rng.normal(size=(4, 1000, 2)))
    assert d['max_rhat'] < 1.01 and d['min_ess_bulk'] > 2500
    stuck = diagnostics(np.repeat(np.arange(4.)[:, None], 100, axis=1)+rng.normal(scale=.01, size=(4, 100)))
    assert stuck['max_rhat'] > 1.5


def test_mcmc_and_rejection_agree_with_exact_posterior():
    model = make_model('mean_variance')
    design, y = [.6], np.array([.8, -1.5])
    mcmc, meta = sample_posterior(model, y, design, np.random.default_rng(3), draws=1000, warmup=500)
    rejection, _ = sample_prior_rejection(model, y, design, np.random.default_rng(4), draws=1000)
    for i, yi in enumerate(y):
        mean, cov = lg.posterior(model, design, yi)
        sd = np.sqrt(np.diag(cov))
        assert np.all(np.abs(mcmc[i].reshape(-1, 2).mean(axis=0)-mean) < 4*sd/np.sqrt(400))
        assert np.all(np.abs(rejection[i].reshape(-1, 2).mean(axis=0)-mean) < 4*sd/np.sqrt(4000))
    assert 0.1 < np.mean(meta['acceptance']) < 0.6
    with pytest.raises(RejectionBudgetExceeded):
        sample_prior_rejection(model, [9.], design, np.random.default_rng(5), draws=100, max_proposals=1000)


def test_thermal_sampler_respects_positive_support():
    model = make_model('thermal')
    samples, _ = sample_posterior(model, [700.], [.01, 65.74], np.random.default_rng(6), draws=50, warmup=100)
    assert np.all(samples > 0)


def test_posterior_monte_carlo_estimate_close_to_exact_for_signed_target():
    # For the signed discrepancy S = b^T theta of the linear-Gaussian example,
    # each outcome's value approximates KL(p(s | y) || p(s)) in closed form.
    model = make_model('linear_gaussian')
    design = [np.pi/8]
    bank = posterior_bank(model, design, np.random.default_rng(7), n_prior=8192, draws=512,
                          warmup=500, n_outer=24, init_bank=256)
    shift = 10.  # a positive target, so that reflection at zero is inactive in practice
    value = posterior_mc_estimate(bank, lambda t: discrepancy(model, t, model.default_reference, 'signed')+shift,
                                  reflect=False)
    b = np.array(model.config['prediction_vector'])
    means, cov = lg.posterior(model, design, bank['y'])
    v0, v1 = b@model.prior_cov@b, b@cov@b
    exact = .5*(np.log(v0/v1)+v1/v0+(means@b)**2/v0-1)
    assert np.mean(value['outcome_values']) == pytest.approx(exact.mean(), abs=.06)
    assert len(value['outcome_values']) == 24
