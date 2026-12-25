"""Exact EIGs of the mean-and-variance example (Section 4.3)."""
import numpy as np
import pytest

from gooed.discrepancies import gaussian_area, gaussian_ks, gaussian_kl
from gooed.exact import mean_variance as mv


@pytest.mark.parametrize('ref', [(0., 1.), (1., .5), (2., 2.)])
@pytest.mark.parametrize('z', [1e-4, .3, 4., 60.])
def test_level_set_nodes_have_the_requested_discrepancy(ref, z):
    theta, w, log_density = mv.kl_level_set(z, *ref, prior_sd=(1.1, 1.), order=24)
    assert np.allclose(mv.kl_discrepancy(theta, *ref), z, rtol=1e-9, atol=1e-12)
    assert w.sum() == pytest.approx(1.) and np.all(w >= 0) and np.isfinite(log_density)


def test_kl_discrepancy_matches_library():
    theta = np.random.default_rng(1).normal(size=(500, 2))
    for ref in [(0., 1.), (1., .5), (2., 2.)]:
        expected = gaussian_kl(ref[0], ref[1], theta[:, 0], np.exp(theta[:, 1]/2))
        assert np.allclose(mv.kl_discrepancy(theta, *ref), expected, rtol=1e-12, atol=1e-12)


def test_parameter_discrepancy_matches_library():
    theta = np.random.default_rng(2).normal(size=(2000, 2))*1.5
    m, sd = theta[:, 0], np.exp(theta[:, 1]/2)
    assert np.allclose(mv.parameter_discrepancy('area', m, theta[:, 1]), gaussian_area(0., 1., m, sd), atol=1e-12)
    assert np.allclose(mv.parameter_discrepancy('ks', m, theta[:, 1]), gaussian_ks(0., 1., m, sd), atol=1e-12)


def test_coarea_quadrature_mass_moment_and_values():
    out = mv.kl_eig_coarea(mv.ANGLES[[0, 8]], score_order=128, observation_order=192, inner_order=64, bound=10.)
    assert out['score_mass'] == pytest.approx(1., abs=1e-10)
    assert np.allclose(out['joint_mass'], 1., atol=1e-10)
    # E[Z] = exp(1/2) - 1/2 under the standard normal prior.
    assert out['score_mean'] == pytest.approx(np.exp(.5)-.5, abs=1e-8)
    # Section 4.3: 0.284 nats at xi = 0 and 0.367 at pi/2.
    assert np.allclose(out['information'], [0.2837215704, 0.3667795880], atol=1e-9)


def test_gauss_hermite_check_agrees_with_coarea():
    gh = mv.kl_eig_gauss_hermite(mv.ANGLES[[0, 8]], outer_order=48, noise_order=24, inner_order=32)
    assert np.allclose(gh, [0.2837215704, 0.3667795880], atol=2e-3)


def test_binned_monte_carlo_is_close_and_below_parameter_eig():
    values = mv.binned_eig_monte_carlo(mv.ANGLES[[0, 8]], seed=0, n=200_000, n_bins=100, n_u=200)
    assert np.allclose(values['kl'], [0.2837, 0.3668], atol=.01)
    assert np.allclose(values['area'], [0.5764, 0.1400], atol=.01)
    assert np.allclose(values['ks'], [0.5350, 0.1167], atol=.01)
    # Data processing: no discrepancy carries more than the parameter EIG.
    for v in values.values():
        assert np.all(v < .5*np.log1p(1/.09))
