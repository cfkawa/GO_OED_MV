# Estimator accuracy, scaling and cost (Section 4.5)

These scripts produce the estimator-accuracy table (Section 4.5), the budget table of the appendix, the
mean-and-variance error controls of the appendix, and the study runs of the ten-parameter example
(summarized in `experiments/ten_parameter/`).

Run from the repository root with

    export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

The exact EIGs are read from `results/mean_variance/exact_kl.json` (`experiments/mean_variance/exact_kl.py`)
and `results/thermal/exact.json` (`experiments/thermal/exact.py`).

## Scripts, in run order

| Step | Command (paper settings) | Output | Supports | Runtime (one core) |
|---|---|---|---|---|
| 1 | `python experiments/estimator_accuracy/run_study.py --model mean_variance --repetition R` for R = 0, 1, 2 (seeds 3518279, 3618282, 3718285) | `results/estimator_accuracy/mean_variance/repeat-R.json` | Table rows "Mean and variance"; appendix mean-and-variance checks | 19-21 min per repetition |
| 2 | `python experiments/estimator_accuracy/run_study.py --model thermal --repetition R` for R = 0, 1, 2 (seeds 4518279, 4618282, 4718285) | `results/estimator_accuracy/thermal/repeat-R.json` | Table rows "Thermal"; fixed-reference estimates at the validation optimum (Section 4.4) | about 20 min per repetition |
| 3 | `python experiments/estimator_accuracy/run_study.py --model ten_dimensional --repetition R` for R = 0, 1, 2 (seeds 3518279, 3618282, 3718285) | `results/ten_parameter/repeat-R.json` | Ten-parameter example (see `experiments/ten_parameter/README.md`) | 22-23 min per repetition |
| 4 | `python experiments/estimator_accuracy/evaluation_refinement.py` | `results/estimator_accuracy/mean_variance/evaluation_refinement.json` | Appendix: "with the largest fits held fixed ... RMSEs to at most 0.0032 nats" | about 20 min |
| 5 | `python experiments/estimator_accuracy/summarize.py` | `results/estimator_accuracy/summary.json` and the printed table | Table `tab:estimator-accuracy`, Table `tab:numerical-budgets`, the cost paragraph, the appendix numbers below | about 1 s |

Runtimes are the wall-clock times recorded in the result files (approximate; see the top-level README); most
of a repetition is the posterior estimator at the medium budget and the BA fits at the large budget. The
repetitions are independent and can run in parallel. Each script refuses to overwrite an existing result unless
`--overwrite` is given; `--quick` runs tiny budgets (a few seconds) and writes to `work/quick/`, and
`summarize.py --quick` summarizes the quick runs that exist. `run_study.py` with `--indices` or `--levels` (a
subset of the cells) or `--seed` (another base seed) writes to `work/partial/`.

## What is computed

`run_study.py` computes, for each candidate design and each budget level of the appendix budget table
(`gooed.study.LEVELS`), the likelihood-kernel, kernel-mixture and BA estimates (`gooed.study.forward_estimates`)
and, at the small and medium budgets, the posterior Monte Carlo estimator with KDEs of Z and of sqrt(Z)
(`gooed.study.posterior_estimates`). The mean-and-variance runs also apply the KDE estimator to exact Gaussian
posterior draws at angle indices 0, 4 and 8 (medium budget, same learning outcomes and prior bank). The
ten-parameter runs add the wider neighbor search and the independent rejection-sampling control described in
`experiments/ten_parameter/README.md`.

Settings that matter for reproducing the paper:

* All pools come from named streams of the repetition seed and are shared by all designs and budgets of a
  repetition (common random numbers); the BA network seed is the repetition seed for every design and budget.
* The kernel's neighbor count is tuned over k in {32, 64, 128, 256, 512} and the mixture weight over
  {1e-6, 1e-4, 1e-3, 0.01, 0.05} on the 4,096 tuning pairs. The largest k is selected in most medium and large
  cells, so the kernel rows of the table depend on this cap (kept as in the paper).
* MCMC outcomes failing the convergence checks (R-hat > 1.01 or bulk ESS < 100, for the parameters or the
  discrepancy) are flagged and kept.
* The thermal runs do not include an independent-draw control (the paper reports none); pass
  `--control-indices 0,4,8` to add prior-rejection controls at those designs.

`summarize.py` reports, per example, estimator and budget: the RMSE against the exact EIG over the nine designs
and three repetitions, the mean error, the selected design per repetition, the number of correct selections and
the selection loss; the learning-model runs per design and repetition at the medium budget (for the posterior
estimator the median over the 27 cells with its range: in the thermal example proposals outside the positive
support skip the likelihood, so the count varies, and the paper's 784,487 is this median; the
mean-and-variance count 786,752 is the same in every cell); the flagged MCMC outcomes; the budget table; and the
mean-and-variance controls (exact-posterior KDE RMSEs 1.53 and 0.102 nats; evaluation refinement).

`evaluation_refinement.py` refits the large-budget kernel (k <= 512) and BA fits of the mean-and-variance runs,
which is deterministic and reproduces the study's fits, and evaluates them unchanged on the first 16,384,
65,536 and 131,072 pairs of the study's evaluation stream with the exact learning marginal N(0, 1.09).

## Reproducibility

The shipped result files were produced by these scripts. With the pinned versions and one thread, rerunning them
reproduces every forward-simulation estimate, tuning choice, BA training record, posterior-estimator value and
standalone model-evaluation count exactly. Timing fields differ, and a rerun also writes the cache-accounting
fields `actual_model_evaluations`, `actual_validation_evaluations` and `shared_banks`, which the shipped files
predate (see the top-level README).
