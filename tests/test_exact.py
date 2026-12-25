"""Closed forms and quadrature of the linear-Gaussian example (Section 4.2)."""
import numpy as np
import pytest

from gooed.exact import linear_gaussian as lg
from gooed.models import make_model

MODEL = make_model('linear_gaussian')


@pytest.mark.parametrize('xi', np.linspace(0, np.pi/2, 5))
def test_closed_forms_agree(xi):
    assert lg.parameter_eig(MODEL, [xi]) == pytest.approx(lg.parameter_eig_angle(xi), abs=1e-13)
    assert lg.signed_eig(MODEL, [xi]) == pytest.approx(lg.signed_eig_angle(xi), abs=1e-13)
    # Gauss-Hermite and the Riemann sum on the (S, Y) grid agree.
    assert lg.kl_eig(MODEL, [xi], order=256) == pytest.approx(lg.kl_eig_grid(xi), abs=2e-5)
    # Data processing: a function of the signed discrepancy carries less information.
    assert lg.kl_eig(MODEL, [xi]) <= lg.signed_eig(MODEL, [xi]) <= lg.parameter_eig(MODEL, [xi])+1e-12


def test_section_values():
    assert lg.parameter_eig_angle(0.) == pytest.approx(1.24706, abs=5e-6)
    assert lg.signed_eig_angle(0.) == pytest.approx(0.94681, abs=5e-6)
    assert lg.kl_eig_grid(0.) == pytest.approx(0.49418, abs=5e-6)
    assert lg.kl_eig_grid(np.pi/8) == pytest.approx(0.70218, abs=5e-6)
    assert lg.parameter_eig_angle(np.pi/2) == pytest.approx(0.94016, abs=5e-6)


def test_posterior_matches_inverse_covariance_form():
    xi = .7
    mean, cov = lg.posterior(MODEL, [xi], 1.3)
    a = np.array([np.cos(xi), np.sin(xi)])
    precision = np.linalg.inv(MODEL.prior_cov)+np.outer(a, a)/MODEL.noise_sd**2
    np.testing.assert_allclose(cov, np.linalg.inv(precision), atol=1e-14)
    np.testing.assert_allclose(mean, np.linalg.solve(precision, a*1.3/MODEL.noise_sd**2), atol=1e-14)
