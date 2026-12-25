"""Goal-oriented optimal experimental design for reducing uncertainty in model validation.

Core library behind the numerical results of the paper:

rng            named random-number streams
models         the four examples (prior, learning model, validation model, reference)
discrepancies  validation discrepancies between Gaussian distributions
simulation     forward-simulated (discrepancy, observation) pools and Sobol prior banks
kde            Gaussian kernel density estimate (posterior Monte Carlo estimator)
mcmc           posterior sampling, rejection sampling and convergence diagnostics
estimators     posterior Monte Carlo, likelihood-kernel, kernel-mixture and BA estimators
study          one cell (design, budget) of the estimator comparison (estimator-accuracy table)
exact          exact expected information gains
io             result files and design lists
"""
__version__ = '1.0.0'
