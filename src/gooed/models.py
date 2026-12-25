"""Learning and validation models, priors and references for the four examples.

Each example in the paper (Section 4) is a pair of models sharing an uncertain
parameter theta:

* the learning experiment, with design xi, gives one observation
  ``Y = G(theta, xi) + eps`` with ``eps ~ N(0, noise_sd^2)``
  (``Model.learning_mean`` returns the noise-free ``G``);
* the validation experiment predicts a Gaussian quantity of interest
  ``N(mu(theta), sigma(theta)^2)`` (``Model.validation_stats``), which is
  compared with the reference distribution by a validation discrepancy
  (``gooed.discrepancies``).

Examples (``make_model(name)``):

``linear_gaussian``  Section 4.2. theta ~ N(0, diag(1, 0.5)), G = a(xi)^T theta
    with a(xi) = (cos xi, sin xi), noise SD 0.3; validation prediction
    N(b^T theta, 0.5^2) with b = (1, 0.4); reference N(0, 0.5^2).
``mean_variance``  Section 4.3. theta ~ N(0, I), same learning model;
    validation prediction N(theta_1, exp(theta_2)) (SD exp(theta_2 / 2));
    reference N(0, 1).
``thermal``  Section 4.4. theta = (k, c_v) with a positive-truncated Gaussian
    prior; the learning experiment is the lumped cooling of a slab of
    thickness L observed at time t (design xi = (L, t)); the validation
    prediction is the six-mode front-face temperature of the heated slab in
    the thermal challenge problem; noise SD 10 for both.
``ten_dimensional``  The ten-parameter example (Section 4.5); prior means and
    SDs, the reference parameter and the design box are drawn from a fixed
    configuration seed (265).

For the thermal and ten-parameter examples the reference mean is the
validation prediction at the reference parameter, mu(theta_ref).

Library module (``from gooed.models import make_model``); model evaluations
are vectorized closed forms and take well under a second per million rows.
"""
from __future__ import annotations

import copy

import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc, truncnorm

EXAMPLES = ('linear_gaussian', 'mean_variance', 'thermal', 'ten_dimensional')


def _rows(x, width):
    x = np.atleast_2d(np.asarray(x, dtype=float))
    if x.shape[1] != width or not np.all(np.isfinite(x)):
        raise ValueError(f'Expected a finite array of shape (n, {width}).')
    return x


def _ten_parameter_configuration():
    """Prior, reference parameter and design box of the ten-parameter example.

    The draw order (prior means, prior SDs, reference parameter redrawn until
    positive, lower design bounds, design widths) defines the configuration
    tabulated in the appendix.
    """
    rng = np.random.default_rng(265)
    mean = rng.uniform(.5, 3., 10)
    scale = rng.uniform(.05, .30, 10)
    reference = rng.normal(mean, scale)
    invalid = reference <= 0
    while invalid.any():
        reference[invalid] = rng.normal(mean[invalid], scale[invalid])
        invalid = reference <= 0
    lo = rng.uniform(.05, .50, 10)
    hi = lo + rng.uniform(.50, 2.50, 10)
    return mean.tolist(), scale.tolist(), reference.tolist(), lo.tolist(), hi.tolist()


def _defaults(name):
    shared = dict(name=name, noise_sd=.3, validation_sd=.5)
    if name == 'linear_gaussian':
        return dict(shared, dim=2, design_dim=1, prior_kind='gaussian',
                    prior_mean=[0., 0.], prior_scale=[1., np.sqrt(.5)],
                    prediction_vector=[1., .4], reference_mean=0., reference_sd=.5,
                    design_lower=[0.], design_upper=[np.pi/2])
    if name == 'mean_variance':
        return dict(shared, dim=2, design_dim=1, prior_kind='gaussian',
                    prior_mean=[0., 0.], prior_scale=[1., 1.],
                    log_scale_coefficient=.5, reference_mean=0., reference_sd=1.,
                    design_lower=[0.], design_upper=[np.pi/2])
    if name == 'ten_dimensional':
        mean, scale, reference, lo, hi = _ten_parameter_configuration()
        return dict(shared, dim=10, design_dim=10, prior_kind='gaussian',
                    prior_mean=mean, prior_scale=scale, reference_parameter=reference,
                    configuration_seed=265, reference_sd=.1, noise_sd=.1,
                    validation_sd=.1, design_lower=lo, design_upper=hi)
    if name == 'thermal':
        # Units: conductivity W/(m K), volumetric heat capacity J/(m^3 K),
        # length m, time s, temperature degC, heat flux W/m^2,
        # convection coefficient W/(m^2 K). The candidate designs (L, t) are
        # listed in data/thermal_candidates.json.
        return dict(shared, dim=2, design_dim=2, prior_kind='positive_gaussian',
                    prior_mean=[.06187, 402250.], prior_scale=[.00923, 39511.],
                    reference_parameter=[.05, 400000.], noise_sd=10., validation_sd=10.,
                    reference_sd=10., heat_flux=3000.,
                    validation_length=.0127, validation_time=1000.,
                    validation_position=0., validation_initial_temperature=25.,
                    cooling_initial_temperature=860., ambient_temperature=25.,
                    convection_coefficient=55., conduction_modes=6)
    raise ValueError(f'Unknown model {name!r}; choose from {EXAMPLES}.')


class Model:
    """One example: prior, learning model, validation model and reference.

    ``config`` holds every setting (it is written into result files so that
    outputs are self-describing).
    """

    def __init__(self, config: dict):
        self.config = copy.deepcopy(config)
        self.name = self.config['name']
        self.dim, self.design_dim = self.config['dim'], self.config['design_dim']
        self.noise_sd = float(self.config['noise_sd'])
        self.prior_mean = np.asarray(self.config['prior_mean'], dtype=float)
        self.prior_scale = np.asarray(self.config['prior_scale'], dtype=float)
        self.prior_cov = np.diag(self.prior_scale ** 2)
        if self.noise_sd <= 0 or np.any(self.prior_scale <= 0):
            raise ValueError('Noise and prior scales must be positive.')
        if float(self.config['validation_sd']) <= 0 or float(self.config['reference_sd']) <= 0:
            raise ValueError('Validation and reference scales must be positive.')
        if 'reference_mean' in self.config:
            reference_mean = self.config['reference_mean']
        else:
            reference_mean = float(self.validation_stats(self.config['reference_parameter'])[0][0])
            self.config['reference_mean'] = reference_mean
        # Reference distribution N(mean, sd^2), stored as [mean, sd].
        self.default_reference = np.array([reference_mean, self.config['reference_sd']], dtype=float)

    def sample_prior(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``n`` prior samples, shape (n, dim)."""
        if n < 1:
            raise ValueError('n must be positive.')
        if self.config['prior_kind'] == 'positive_gaussian':
            return truncnorm.rvs(-self.prior_mean/self.prior_scale, np.inf,
                                 loc=self.prior_mean, scale=self.prior_scale,
                                 size=(n, self.dim), random_state=rng)
        return rng.normal(self.prior_mean, self.prior_scale, (n, self.dim))

    def log_prior(self, theta) -> np.ndarray:
        """Normalized prior log density; -inf outside the support."""
        theta = _rows(theta, self.dim)
        result = -.5*np.sum(((theta-self.prior_mean)/self.prior_scale)**2, axis=1)
        result -= np.sum(np.log(self.prior_scale)) + .5*self.dim*np.log(2*np.pi)
        if self.config['prior_kind'] == 'positive_gaussian':
            # Truncation to the positive orthant renormalizes each coordinate.
            result -= np.sum(np.log(ndtr(self.prior_mean/self.prior_scale)))
            result = np.where((theta > 0).all(axis=1), result, -np.inf)
        return result

    def learning_vector(self, design) -> np.ndarray:
        """a(xi) = (cos xi, sin xi) of the linear learning models."""
        if self.name not in {'linear_gaussian', 'mean_variance'}:
            raise TypeError('The learning model of this example is nonlinear.')
        x = np.asarray(design, dtype=float).reshape(-1)
        if x.size != 1:
            raise ValueError('An angle design has one coordinate.')
        return np.array([np.cos(x[0]), np.sin(x[0])])

    def learning_mean(self, theta, design) -> np.ndarray:
        """Noise-free learning observation G(theta, xi), one value per row of theta.

        ``design`` is one design or one design per row of ``theta``.
        """
        theta = _rows(theta, self.dim)
        d = _rows(design, self.design_dim)
        if len(d) not in (1, len(theta)):
            raise ValueError('Provide one design or one design per parameter row.')
        if self.name in {'linear_gaussian', 'mean_variance'}:
            return theta[:, 0]*np.cos(d[:, 0])+theta[:, 1]*np.sin(d[:, 0])
        if self.name == 'ten_dimensional':
            t1, t2, t3, t4, t5, t6, t7, t8, t9, t10 = theta.T
            d1, d2, d3, d4, d5, d6, d7, d8, d9, d10 = d.T
            return (t1*d1+t2*d2**2+t3**2*d3+np.sin(t4*d4)
                    + np.exp(np.clip(.15*t5, -50, 50))*d5+t6*np.sqrt(np.abs(d6)+1e-12)
                    + .25*t7*t1*d7+.15*t8**2*d8**2+np.cos(t9+d9)+.10*t10*d10**3
                    + .05*t2*t5*d1*d5-.03*t4*t9*d4*d9+.02*t6*t10*d6*d10)
        if self.name == 'thermal':
            if np.any(theta <= 0) or np.any(d[:, 0] <= 0) or np.any(d[:, 1] < 0):
                raise ValueError('Thermal parameters and length must be positive; time nonnegative.')
            k, c = theta.T
            length, time = d.T
            cfg = self.config
            # Lumped cooling from the initial temperature toward ambient, with
            # time constant tau = c L / (h + k / L).
            tau = c*length/(cfg['convection_coefficient']+k/length)
            return (cfg['ambient_temperature']
                    + (cfg['cooling_initial_temperature']-cfg['ambient_temperature'])*np.exp(-time/tau))
        raise ValueError(self.name)

    def validation_stats(self, theta) -> tuple[np.ndarray, np.ndarray]:
        """Mean and SD of the Gaussian validation prediction for each row of theta."""
        theta = _rows(theta, self.dim)
        cfg = self.config
        if self.name == 'linear_gaussian':
            mean = theta@np.asarray(cfg['prediction_vector'])
        elif self.name == 'mean_variance':
            return theta[:, 0], np.exp(cfg['log_scale_coefficient']*theta[:, 1])
        elif self.name == 'ten_dimensional':
            t1, t2, t3, t4, t5, t6, t7, t8, t9, t10 = theta.T
            mean = (.64*t1+.40*t2*t2+1.21*t3+.08*t1*t3+np.sin(t4+.60)
                    + .65*np.exp(np.clip(.10*t5, -50, 50))+.15*t6*t6*np.sqrt(.90)
                    + .0375*t7*t8+np.cos(.70*t9)+.096*t10**3+.055*t2*t6
                    - .0168*t4*t9+.02*t5*t7*t10)
        elif self.name == 'thermal':
            if np.any(theta <= 0):
                raise ValueError('Thermal parameters must be positive.')
            k, c = theta.T
            length = cfg['validation_length']
            ratio = cfg['validation_position']/length
            # Truncated Fourier series of the constant-flux slab solution.
            fourier = k/c*cfg['validation_time']/length**2
            modes = np.arange(1, cfg['conduction_modes']+1, dtype=float)
            series = np.sum(np.exp(-fourier[:, None]*np.pi**2*modes**2)*np.cos(modes*np.pi*ratio)/modes**2, axis=1)
            mean = (cfg['validation_initial_temperature']
                    + cfg['heat_flux']*length/k*(fourier+1/3-ratio+.5*ratio**2-2/np.pi**2*series))
        else:
            raise ValueError(self.name)
        return mean, np.full(len(theta), cfg['validation_sd'], dtype=float)

    def candidate_designs(self, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """Candidate learning designs, shape (n, design_dim).

        Angle designs are ``linspace(0, pi/2, n)``. For the ten-parameter
        example, ``n > 1`` gives a Latin-hypercube sample of the design box and
        ``n = 1`` the box midpoint. The paper's ten designs are the nine
        Latin-hypercube points ``candidate_designs(9, named_rng(246810,
        'ten_dimensional', 'designs'))`` followed by the midpoint
        (``nominal_design()``); they are stored in
        data/ten_parameter_candidates.json because the sample depends on the
        SciPy version. Thermal designs are read from data/thermal_candidates.json.
        """
        if n < 1:
            raise ValueError('n must be positive.')
        if 'design_lower' not in self.config:
            raise ValueError(f'The {self.name} candidate designs are read from a file.')
        lo, hi = np.array(self.config['design_lower']), np.array(self.config['design_upper'])
        if n == 1:
            return self.nominal_design()[None, :]
        if self.design_dim == 1:
            return np.linspace(lo[0], hi[0], n)[:, None]
        return qmc.scale(qmc.LatinHypercube(self.design_dim, seed=rng).random(n), lo, hi)

    def nominal_design(self) -> np.ndarray:
        """Midpoint of the design box."""
        return (np.array(self.config['design_lower'])+np.array(self.config['design_upper']))/2


def make_model(name: str, **overrides) -> Model:
    """Build one of the examples; keyword arguments override single settings."""
    config = _defaults(name)
    for key, value in overrides.items():
        if key not in config and key != 'reference_mean':
            raise ValueError(f'Unknown model setting {key!r}.')
        config[key] = value.tolist() if isinstance(value, np.ndarray) else value
    return Model(config)


class CountedModel:
    """A model wrapper that counts prior draws and model evaluations.

    The posterior Monte Carlo estimator is charged for every learning-model
    and validation-model evaluation it makes (the run counts in the
    estimator-accuracy table and the budget table).
    """

    COUNTERS = ('prior_draws', 'learning_evaluations', 'validation_evaluations',
                'prior_density_evaluations')

    def __init__(self, model: Model):
        self.model = model
        self.counts = {key: 0 for key in self.COUNTERS}

    def __getattr__(self, name):
        return getattr(self.model, name)

    def sample_prior(self, n, rng):
        self.counts['prior_draws'] += n
        return self.model.sample_prior(n, rng)

    def log_prior(self, theta):
        self.counts['prior_density_evaluations'] += len(np.atleast_2d(theta))
        return self.model.log_prior(theta)

    def learning_mean(self, theta, design):
        self.counts['learning_evaluations'] += len(np.atleast_2d(theta))
        return self.model.learning_mean(theta, design)

    def validation_stats(self, theta):
        self.counts['validation_evaluations'] += len(np.atleast_2d(theta))
        return self.model.validation_stats(theta)
