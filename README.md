# Bayesian Goal-Oriented Optimal Experimental Design for Reducing Uncertainty in Model Validation

Code and results for the paper

> Codie Fiedler Kawaguchi, Caleb Dahlke, Eric Johnsen, Xun Huan.
> *Bayesian Goal-Oriented Optimal Experimental Design for Reducing Uncertainty in Model Validation.*

The paper designs a learning experiment so that its data are most informative about the outcome of a later
validation experiment. The quantity of interest is the validation discrepancy Z, which measures how far the
model's predicted distribution of the validation quantity is from a validation reference (by the
Kullback-Leibler divergence, the area metric or the Kolmogorov distance), and a design is scored by the expected
information gain (EIG) about Z, either for a fixed reference (Version I) or averaged over prospective references
(Version II). This repository implements the three estimators
of Section 3 (the posterior Monte Carlo estimator, the likelihood-kernel estimator with its kernel-mixture
variant, and the Barber-Agakov (BA) variational estimator), exact EIGs by closed form or quadrature
where they exist, and every computation behind the numerical results of Section 4 and the appendix for the four
examples: a linear-Gaussian example (also with replicated observations), a validation distribution with
uncertain mean and variance, a thermal example, and a ten-parameter nonlinear example.

## Citation

Codie Fiedler Kawaguchi, Caleb Dahlke, Eric Johnsen, Xun Huan. *Bayesian Goal-Oriented Optimal Experimental
Design for Reducing Uncertainty in Model Validation.*

Journal and DOI will be added on publication.

## License

The code is released under the MIT License; see `LICENSE`.

## Requirements and installation

Python 3.11 or later with NumPy, SciPy, PyTorch (CPU) and Matplotlib; pytest for the tests. The versions that
produced the results are pinned in `requirements.txt` (Python 3.11.8, numpy 2.3.5, scipy 1.16.3, torch 2.5.1,
matplotlib 3.10.7):

    pip install -r requirements.txt
    pip install -e ".[test]"      # the package and pytest; or, without installing: export PYTHONPATH=src

All runs of the paper were single-threaded. Set

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

before running anything (the BA fits also set one PyTorch thread). Every command below is run from the
repository root.

## Repository layout

```
README.md                      this file
LICENSE                        MIT License
reproduce.sh                   ordered commands: tests, summaries and figures, full reruns per example
pyproject.toml                 package metadata (package gooed, src layout)
requirements.txt               pinned versions used for the paper
src/gooed/                     library
  rng.py                       named random-number streams (named_rng, derived_seed, REPETITION_STRIDE)
  models.py                    the four examples: priors, learning and validation models, references
  discrepancies.py             KL, area and Kolmogorov discrepancies between Gaussians
  simulation.py                forward-simulated (Z, Y) pools with common random numbers; Sobol prior points
  kde.py                       Gaussian kernel density estimate (posterior Monte Carlo estimator)
  mcmc.py                      adaptive Metropolis, prior rejection sampling, R-hat and bulk ESS
  estimators/posterior_mc.py   posterior Monte Carlo estimator
  estimators/likelihood_kernel.py  likelihood kernel, kernel mixture, Sobol marginal, tuning of k and alpha
  estimators/variational.py    BA estimator (mixture density network)
  exact/                       exact EIGs: linear_gaussian.py, mean_variance.py, thermal.py
  study.py                     one cell (design, budget level) of the estimator comparison of Section 4.5
  io.py                        JSON result files, design lists, summary statistics
experiments/                   one folder per example; each has a README with commands, settings and runtimes
                               (helpers shared within a folder: thermal_setup.py, mean_variance_setup.py,
                               replicated_setup.py)
  linear_gaussian/             Section 4.2
  mean_variance/               Section 4.3
  thermal/                     Section 4.4
  estimator_accuracy/          Section 4.5: estimator-accuracy table, budget table, mean-and-variance error controls
  ten_parameter/               Section 4.5, ten-parameter nonlinear example (summary of the estimator_accuracy runs)
  replicated_linear_gaussian/  Section 4.5, vector learning observations
figures/                       one script per manuscript figure; output/ holds the PDFs and PNG versions
data/                          candidate designs of the thermal and ten-parameter examples
results/                       the result files (JSON) behind every number and figure of the paper
tests/                         pytest checks (about 10 s)
```

## Quick start

    python -m pytest -q                       # 74 tests, about 10 s
    bash reproduce.sh                         # tests, every summary and every figure from the shipped results, under a minute

`reproduce.sh` (default action) writes the summaries to `work/summaries/`, checks that they equal the shipped
ones in `results/` (apart from timing fields) and redraws the six figures into `figures/output/`. To redraw a
single figure, run its script, e.g. `python figures/thermal_mechanism.py`; every figure script takes
`--results DIR` (default `results/`) and `--output-dir DIR` (default `figures/output/`).

Every script that takes more than a few seconds has a `--quick` option with tiny budgets that runs in seconds
(at most about a minute) and writes to `work/quick/` (never to `results/`), e.g. the whole estimator comparison
for one example and its summary:

    python experiments/estimator_accuracy/run_study.py --model mean_variance --quick --overwrite
    python experiments/estimator_accuracy/summarize.py --quick --overwrite

The summaries of these studies (`experiments/estimator_accuracy/summarize.py`,
`experiments/ten_parameter/summarize.py`, and the `summarize` stage of `experiments/mean_variance/objectives.py`
and `reference_grid_fit.py`) also take `--quick` and then combine the quick repetitions that exist.

## Reproducing the paper

The table lists each manuscript result, the scripts that compute it (in run order), the output files and the
runtime on one core. Runtimes are the wall-clock times recorded in the result files (`seconds` fields),
measured single-threaded on an Apple-silicon laptop shared with other jobs; treat them as approximate. The
example READMEs, the script docstrings and `reproduce.sh` quote the same values. Scripts that take
`--repetition R` are run for R = 0, 1, 2; the repetitions are independent and can run in parallel.
`reproduce.sh` contains the same commands grouped by example, and each `experiments/<example>/README.md` gives
the settings and the numbers each script supports.

| Manuscript result | Scripts | Output | Runtime (one core) |
|---|---|---|---|
| Section 4.2, exact parameter, signed-discrepancy and KL-discrepancy EIGs (1.247, 0.947, 0.494 to 0.702, ...) | `experiments/linear_gaussian/exact_values.py` | `results/linear_gaussian/exact.json` | 6 s |
| Section 4.2, figure of the linear-Gaussian example | `figures/linear_gaussian_mechanism.py` | `figures/output/linear-gaussian-mechanism.pdf` | 2 s |
| Section 4.2 and appendix "Linear-Gaussian settings and checks", check of the forward-simulation estimators (0.0062, 0.0037 to 0.0021 nats) | `experiments/linear_gaussian/forward_check.py --repetition R`, `forward_check_summary.py` | `results/linear_gaussian/forward_check/repeat-R.json`, `forward_check_summary.json` | 6 min per repetition |
| Section 4.3, exact KL objective (0.284 and 0.367 nats) and its Gauss-Hermite check | `experiments/mean_variance/exact_kl.py` | `results/mean_variance/exact_kl.json` | 1.7 min |
| Section 4.3, exact area and Kolmogorov objectives (0.576, 0.535 nats) | `experiments/mean_variance/exact_area_ks.py` | `results/mean_variance/exact_area_ks.json` | 2 min (2 GB memory) |
| Section 4.3, figure of mean-and-variance objectives | `experiments/mean_variance/objectives.py fit --repetition R`, `objectives.py summarize`, `figures/mean_variance_objectives.py` | `results/mean_variance/objectives/repeat-R.json`, `objectives.json`, `figures/output/mean-variance-objectives.pdf` | 36-39 min per repetition |
| Section 4.3, figure of reference-grid optima | `experiments/mean_variance/reference_grid_exact.py`, `figures/reference_grid_optima.py` | `results/mean_variance/reference_grid_exact.json`, `figures/output/reference-grid-optima.pdf` | 3.6 min |
| Appendix "Reference-grid settings", figure of reference-grid estimators | `experiments/mean_variance/reference_grid_fit.py fit --repetition R`, `reference_grid_fit.py summarize`, `figures/reference_grid_estimators.py` | `results/mean_variance/reference_grid/repeat-R.json`, `reference_grid_estimates.json`, `figures/output/reference-grid-estimators.pdf` | 21-34 min per repetition |
| Section 4.4, fixed-reference exact EIGs (1.277 / 0.069, 1.158 / 0.312, 0.042; gains for shifted references) | `experiments/thermal/exact.py` | `results/thermal/exact.json` | 21 s |
| Section 4.4, figure of the thermal example (realized information, 96% of outcomes) | `experiments/thermal/realized_information.py`, `figures/thermal_mechanism.py` | `results/thermal/realized_information.json`, `figures/output/thermal-mechanism.pdf` | 20 s |
| Section 4.4 and appendix "Fixed and shifted references", kernel-mixture gains (0.241, 0.278, 0.324) and RMSEs | `experiments/thermal/shifted_references.py --repetition R` | `results/thermal/shifted_references/repeat-R.json` | 4-8 min per repetition |
| Section 4.4, exact prospective (Version II) and representative-reference EIGs (0.363, 0.255) | `experiments/thermal/exact_version2.py` | `results/thermal/exact_version2.json` | 11 min |
| Section 4.4, figure of the thermal example with prospective references | `experiments/thermal/prospective.py --repetition R`, `prospective_refinement.py --repetition R`, `figures/thermal_version2.py` | `results/thermal/prospective/repeat-R.json`, `prospective_refinement/repeat-R.json`, `figures/output/thermal-version2.pdf` | 8-14 min and 7-11 min per repetition |
| Appendix "Prospective validation settings and checks", BA check (0.0049 nats) | `experiments/thermal/prospective_ba.py --repetition R` | `results/thermal/prospective_ba/repeat-R.json` | 9-10 min per repetition |
| Section 4.4 and appendix "Thermal model and exact calculations", quadrature refinement (below 1e-4 nats) | `experiments/thermal/exact_refinement.py` | `results/thermal/exact_refinement.json` | 14 min |
| Section 4.4, the thermal appendix and Section 5, every thermal number (incl. 0.306 / 0.309 at the validation optimum) | `experiments/thermal/summary.py` (after the thermal runs of `estimator_accuracy`) | `results/thermal/summary.json` | 1 s |
| Section 4.5, table of estimator accuracy and the cost paragraph; appendix table of budgets | `experiments/estimator_accuracy/run_study.py --model mean_variance --repetition R`, the same with `--model thermal`, `summarize.py` | `results/estimator_accuracy/{mean_variance,thermal}/repeat-R.json`, `results/estimator_accuracy/summary.json` | 19-21 min per repetition and example |
| Appendix "Mean-and-variance settings and checks", error controls (exact-posterior KDE RMSEs 1.53 and 0.102; 0.0032 nats with more evaluation pairs) | `experiments/estimator_accuracy/evaluation_refinement.py`, `summarize.py` | `results/estimator_accuracy/mean_variance/evaluation_refinement.json`, `summary.json` | 20 min |
| Section 4.5, ten-parameter nonlinear example, and appendix "Ten-parameter model and settings" | `experiments/estimator_accuracy/run_study.py --model ten_dimensional --repetition R`, `experiments/ten_parameter/summarize.py` | `results/ten_parameter/repeat-R.json`, `results/ten_parameter/summary.json` | 22-23 min per repetition |
| Appendix table of ten-parameter settings | `gooed.models` (`make_model('ten_dimensional').config`, configuration seed 265); designs in `data/ten_parameter_candidates.json` | `model` field of `results/ten_parameter/repeat-R.json` | instant |
| Section 4.5, vector learning observations, and appendix "Replicated learning observations" | `experiments/replicated_linear_gaussian/run.py` (21 jobs), `run_full_covariance.py` (162 fits), `summarize.py` | `results/replicated_linear_gaussian/estimators/`, `full_covariance/`, `summary.json` | 21 CPU hours (jobs) and 108 CPU hours (fits, mostly m = 64) |

The exact KL values of `exact_kl.py` and `experiments/thermal/exact.py` are also the reference values of the
estimator-accuracy table, so those two scripts run before `estimator_accuracy/summarize.py`. A complete rerun
takes about 140 CPU hours, of which about 130 are the replicated linear-Gaussian example; everything else takes
about 9 CPU hours.

## Notes on reproducibility

* **Named random streams.** The random draws of the estimators and studies come from
  `gooed.rng.named_rng(seed, *keys)`, a NumPy generator seeded by a hash of the seed and a tuple of key strings,
  so each pool and chain has its own stream; the BA network initializations and the Sobol scrambling get integer
  seeds, either the repetition seed itself or one drawn from a named stream (`gooed.rng.derived_seed`). Any cell
  can therefore be recomputed on its own. Three computations use plain NumPy seeds instead: the Monte Carlo reference of the area and Kolmogorov EIGs
  (`experiments/mean_variance/exact_area_ks.py`, seeds 11 and 12), the prior-predictive outcomes of the
  thermal-mechanism figure (`experiments/thermal/realized_information.py`, seed 20261101) and the configuration
  of the ten-parameter example (`gooed.models`, seed 265). Repetition r uses the base seed + 100003 r
  (`gooed.rng.REPETITION_STRIDE`); the base seeds are given in each script and README.
* **Stream keys and seeds.** Some key strings and seeds look arbitrary or historical, for example the keys
  `'objective-evaluation-v1'` and `'original-outer'`, the key `'scalar'` for the mean input of the replicated
  example, and the seed 20261101. They are kept because they determine the draws: changing any key or seed
  changes the results. The scripts name their keys without repeating this note.
* **Common random numbers.** Within a repetition, the parameter and noise draws do not depend on the design, so all
  designs, budgets, discrepancies and references share the same draws and differences between designs are
  paired. A smaller pool is a prefix of a larger one.
* **Cached model outputs and prior densities.** The estimator-accuracy driver keeps one forward-bank cache
  per repetition and budget. Parameter draws, validation outputs and discrepancies are reused across designs;
  learning responses are recomputed for each design. The prior discrepancy KDE is also reused across designs
  and the independent-posterior controls, separately for each coordinate and prior bank. Posterior draws and
  posterior KDEs remain specific to each learning outcome. The evaluation refinement and mean-and-variance
  objective drivers also reuse their forward banks. Random-stream keys and sample ordering are unchanged.
  In the estimator-accuracy files, `forward.model_evaluations` and the posterior `validation_evaluations` give
  the standalone counts, as if nothing were reused. Files written with caching also record the calls executed
  in each cell (`forward.actual_model_evaluations`, posterior `actual_validation_evaluations`) and, in
  `shared_banks`, the validation evaluations and prior-KDE fits accumulated across designs at each budget.
  The shipped files predate these three fields; reuse changes no estimate and no standalone count.
* **Determinism.** Everything runs on the CPU. With the pinned versions and one thread, rerunning a script
  reproduces the shipped estimates and counts exactly; only timing fields and the cache-accounting fields above
  differ. The BA fits are deterministic given their seed, so no network weights are stored. With other library
  versions or on other platforms the results can differ slightly (round-off in the closed forms and quadrature, small changes in the iterative BA
  fits and MCMC chains). Figures are written without a creation date, so the PDFs are byte-identical across
  reruns.
* **Shipped results.** `results/` holds every result file, so the summaries and figures can be regenerated without
  any long computation (`bash reproduce.sh`). Each script refuses to replace an existing result unless
  `--overwrite` is given.
* **Replicated linear-Gaussian example.** The m = 16 and m = 64 result files of this example (12 estimator jobs and
  108 full-covariance fits, about 125 CPU hours) are stored results of the original computation with identical
  settings and were not rerun for this release; they carry a short `note` field. The m = 1 and m = 4 jobs were
  rerun with this code and match their stored values exactly. All other result files were produced by the code
  in this repository.
* **Settings.** All settings are those of the paper's runs, including the neighbor grid k <= 512 of the
  estimator-accuracy table and the wider grids of the other studies; each example README lists them.

## Glossary: paper notation and code names

| Paper | Code |
|---|---|
| parameters theta | `theta`; prior and models in `gooed.models` (`Model.sample_prior`, `learning_mean`, `validation_stats`) |
| learning design xi | `design`; an angle `xi` in the linear-Gaussian and mean-and-variance examples, (L, t) in the thermal example |
| learning observation Y | `y` (`m` replicates: an array with m columns) |
| validation discrepancy Z | `z`; `gooed.discrepancies.discrepancy(model, theta, reference, metric)` with `metric` in `'kl'`, `'area'`, `'ks'`, `'signed'` |
| validation reference | `reference = [mean, sd]`; `Model.default_reference` |
| EIG about Z | `information` in exact-value files, `estimate` (mean over evaluation pairs) in estimator results |
| posterior Monte Carlo estimator | `gooed.estimators.posterior_mc`; result keys `mcmc` (with `raw` = KDE of Z, `sqrt` = KDE of sqrt(Z)) and `independent` (exact or rejection posterior draws) |
| likelihood-kernel estimator ("kernel") | `gooed.estimators.likelihood_kernel.KernelConditional`, `tune_kernel`; result key `kernel` |
| number of neighbors k | `k`, `selected_k`, `k_grid` (`STUDY_K_GRID`, `WIDE_K_GRID`, `TEN_PARAMETER_K_GRID`, `ADAPTIVE_K_GRID`) |
| marginal density r(y) | `ForwardMarginal` (mixture over scrambled Sobol prior points) or the exact Gaussian marginal |
| kernel mixture, weight alpha | `mixture_log_prob`; `alpha`, `selected_alpha`, `ALPHA_GRID`; result key `kernel_mixture` |
| Barber-Agakov (BA) estimator | `gooed.estimators.variational.fit_ba`, `BA_OPTIONS`; result key `ba` |
| Version I (fixed reference) | the default everywhere: `reference` is one [mean, sd] |
| Version II (prospective reference) | exact: `gooed.exact.thermal.reference_mean_weights` and `experiments/thermal/exact_version2.py` (key `version_II` of `results/thermal/exact_version2.json`); estimates: `experiments/thermal/prospective*.py` |
| ten-parameter example | model name `ten_dimensional` (`make_model('ten_dimensional')`, `run_study.py --model ten_dimensional`); folders `experiments/ten_parameter/` and `results/ten_parameter/` |
| small / medium / large budgets | `gooed.study.LEVELS` |
| repetition | `repetition` (`--repetition R`), seed = base seed + 100003 R; files `repeat-R.json` |
