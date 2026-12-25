"""Thermal quadrature (Section 4.4): closed forms, grid invariants and information orderings."""
import numpy as np
import pytest

from gooed.exact import thermal as tx
from gooed.io import load_designs, repo_root
from gooed.models import make_model

MODEL = make_model('thermal')
DESIGNS = load_designs(repo_root()/'data'/'thermal_candidates.json')
COARSE = dict(nk=120, nf=426)


def test_responses_match_model():
    rng = np.random.default_rng(1)
    theta = MODEL.sample_prior(200, rng)
    np.testing.assert_allclose(tx.validation_response(theta[:, 0], theta[:, 1]), MODEL.validation_stats(theta)[0],
                               rtol=0, atol=1e-10)
    for design in DESIGNS:
        np.testing.assert_allclose(tx.learning_response(theta[:, 0], theta[:, 1], *design),
                                   MODEL.learning_mean(theta, design), rtol=0, atol=1e-10)


def test_reference_means_and_cooling_times():
    assert tx.reference_mean() == pytest.approx(869.4776, abs=5e-5)
    assert tx.reference_mean(20.) == pytest.approx(tx.reference_mean()+20.)
    assert tx.reference_mean() == pytest.approx(MODEL.default_reference[0], abs=1e-10)
    assert tx.representative_reference_mean() == pytest.approx(817.5068, abs=5e-5)
    assert [round(tx.nominal_cooling_time(L), 2) for L in (.002, .01, .05)] == [9.36, 65.74, 357.64]
    # The candidates are 1/4, 1 and 4 times the nominal cooling time.
    expected = [[L, round(f*tx.nominal_cooling_time(L), 2)] for L in (.002, .01, .05) for f in (.25, 1., 4.)]
    np.testing.assert_array_equal(expected, DESIGNS)


def test_kf_grid_inverts_the_validation_response():
    grid = tx.kf_grid(tx.reference_mean(), **COARSE)
    assert grid.weights.sum() == pytest.approx(1.)
    assert np.all(grid.weights[np.isnan(grid.c)] == 0)
    i, j = np.nonzero(~np.isnan(grid.c))
    f = tx.validation_response(grid.k[i], grid.c[i, j])
    np.testing.assert_allclose(f, grid.mu+grid.r[j], atol=0.05)
    # The pushforward of the prior matches Monte Carlo moments of F.
    theta = MODEL.sample_prior(200000, np.random.default_rng(2))
    F = MODEL.validation_stats(theta)[0]
    pf = grid.weights.sum(0)
    assert np.sum(pf*(grid.mu+grid.r)) == pytest.approx(F.mean(), abs=0.5)


def test_fold_preserves_mass():
    r = np.linspace(-5., 12., 18)
    values = np.random.default_rng(3).random(18)
    folded = tx.fold(values, r)
    assert folded.sum() == pytest.approx(values.sum())
    assert folded[0] == values[5] and folded[1] == values[4]+values[6]


@pytest.mark.parametrize('index', [1, 5, 7])
def test_information_orderings_and_values(index):
    # Z is a function of F, which is a function of theta: validation <= predictive <= parameter EIG.
    mu = tx.reference_mean()
    values = tx.eigs(mu, tuple(DESIGNS[index]), tx.kf_grid(mu, **COARSE), dy=0.5)
    assert 0 < values['validation'] <= values['predictive'] <= values['parameter']
    paper = {1: (1.27696, 0.06923), 5: (0.15737, 0.04174), 7: (1.15803, 0.31178)}[index]
    assert values['parameter'] == pytest.approx(paper[0], abs=5e-3)
    assert values['validation'] == pytest.approx(paper[1], abs=5e-3)


def test_reference_mean_weights():
    mus = np.arange(540., 1160.+1e-9, 10.)
    weights, mass = tx.reference_mean_weights(mus)
    assert weights.sum() == pytest.approx(1.)
    assert np.all(weights >= 0) and 0.999 < mass < 1.
    # The weighted mean of the grid equals the mean of F from a wide (k, f) grid.
    wide = tx.kf_grid(850., nk=400, nf=3401, r_lo=-900., r_hi=1500.)
    mean_f = np.sum(wide.weights.sum(0)*(850.+np.linspace(-900., 1500., 3401)))
    assert np.sum(weights*mus) == pytest.approx(mean_f, abs=0.5)


def test_exact_posteriors_are_normalized():
    grids = tx.PosteriorGrids(tx.reference_mean(), n=81, nk=60, nf=301)
    g_kc, g_kf = grids.learning_means(tuple(DESIGNS[7]))
    assert grids.parameter_posterior(g_kc, 500.).sum() == pytest.approx(1.)
    assert grids.discrepancy_posterior(g_kf, 500.).sum() == pytest.approx(1.)
    assert grids.prior_z.sum() == pytest.approx(1.)


def test_prior_mass_outside_the_quadrature_window():
    # The window [mu - 500, mu + 1200] degC of kf_grid drops almost no prior mass of F for the fixed
    # references and about 0.1% at the largest Version II reference mean; compare with the pushforward
    # of the prior on the wide grid of reference_mean_weights.
    assert tx.prior_mass_outside_window(tx.reference_mean()) < 1e-8
    outside = tx.prior_mass_outside_window(1160.)
    assert outside == pytest.approx(1.1e-3, rel=0.05)
    wide = tx.kf_grid(850., nk=400, nf=3401, r_lo=-900., r_hi=1500.)
    f = 850.+wide.r
    assert 1-wide.weights.sum(0)[(f >= 660.) & (f <= 2360.)].sum() == pytest.approx(outside, rel=0.05)
