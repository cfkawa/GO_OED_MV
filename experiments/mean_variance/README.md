# Mean-and-variance example (Section 4.3)

These scripts produce the exact objectives, the estimated objectives and the reference grid of the
mean-and-variance example: Figure "mean-and-variance objectives" (`mean-variance-objectives.pdf`), Figure
"reference-grid optima" (`reference-grid-optima.pdf`), the appendix Figure "reference-grid estimators"
(`reference-grid-estimators.pdf`), the numbers quoted with them, and the exact KL values used by the
mean-and-variance rows of the estimator-accuracy table (`experiments/estimator_accuracy/`).

Run from the repository root with

    export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

## Scripts, in run order

| Step | Command (paper settings) | Output | Supports | Runtime (one core) |
|---|---|---|---|---|
| 1 | `python experiments/mean_variance/exact_kl.py` | `results/mean_variance/exact_kl.json` | Exact KL EIG (0.284 nats at 0, 0.367 at pi/2, 23% less at 0); Gauss-Hermite check within 5.54e-5; parameter and predictive EIG 1.247 | 1.7 min (coarea 19 s, check 84 s) |
| 2 | `python experiments/mean_variance/exact_area_ks.py` | `results/mean_variance/exact_area_ks.json` | Exact area and Kolmogorov EIGs (0.576 and 0.535 at 0; about 0.14 and 0.12 near pi/2); KL control within 3e-4 | 2 min (1 min per seed; 2 GB memory) |
| 3 | `python experiments/mean_variance/objectives.py fit --repetition R` for R = 0, 1, 2 (seeds 3518279, 3618282, 3718285) | `results/mean_variance/objectives/repeat-R.json` | Kernel and BA objective curves | 36-39 min per repetition |
| 4 | `python experiments/mean_variance/objectives.py summarize` | `results/mean_variance/objectives.json` | Figure "mean-and-variance objectives"; all three choices recovered at both budgets; RMSE at most 0.0053 for each discrepancy | about 1 s |
| 5 | `python experiments/mean_variance/reference_grid_exact.py` | `results/mean_variance/reference_grid_exact.json` | Figure "reference-grid optima"; eight of nine references move away from 0 with gains 0.047-0.954; mean-0 references select 0, pi/4, pi/2; top-two gap 0.000946 | 3.6 min (with the lower-order check) |
| 6 | `python experiments/mean_variance/reference_grid_fit.py fit --repetition R` for R = 0, 1, 2 (seeds 6301709, 6401712, 6501715) | `results/mean_variance/reference_grid/repeat-R.json` | Reference-grid kernel and BA estimates | 21-34 min per repetition |
| 7 | `python experiments/mean_variance/reference_grid_fit.py summarize` | `results/mean_variance/reference_grid_estimates.json` | Figure "reference-grid estimators"; BA 27/27 at both counts, kernel 23/27 and 25/27 with mean selection losses 0.00032 and 0.00007 | about 1 s |

Steps 1-2 must precede step 4 and step 5 must precede step 7; the repetitions of steps 3 and 6 are
independent and can run in parallel. The figures are then drawn by

    python figures/mean_variance_objectives.py
    python figures/reference_grid_optima.py
    python figures/reference_grid_estimators.py

which write `figures/output/<name>.pdf` and `.png` (a few seconds each). Every script refuses to overwrite
an existing result unless `--overwrite` is given; `--quick` runs low orders or tiny budgets (seconds) and
writes to `work/quick/`, and `summarize --quick` combines the quick repetitions that exist (for
`reference_grid_fit.py`, after `reference_grid_exact.py --quick`). `mean_variance_setup.py` holds the settings
shared by the scripts (reference-grid prior, references, seeds).

## What is computed

**Exact KL objective** (`gooed.exact.mean_variance.kl_eig_coarea`). Given Z = z, the parameter lies on a
level set of the KL discrepancy, parameterized by the log-variance parameter with two branches of the mean
parameter; the coarea formula gives its density, and p(y | z) is a mixture of the Gaussian learning
likelihoods over Gauss-Legendre nodes on that set. The EIG integrates p(z) p(y | z) log[p(y | z) / p(y)]
with z = u / (1 - u) on 512 Gauss-Legendre nodes in u and y on 320 nodes over [-12, 12]. The check
(`kl_eig_gauss_hermite`) replaces the outer integral by Gauss-Hermite quadrature over (theta, noise)
(orders 128 and 48) and agrees within 5.54e-5.

**Exact area and Kolmogorov objectives** (`binned_eig_monte_carlo`). 2e7 prior draws per run (NumPy
generator seeds 11 and 12); the discrepancy is cut into 4,000 equal-probability bins, and within each bin
the learning mean a^T theta is histogrammed on 800 bins over [-6, 6] and convolved with the noise density,
giving p(y | bin) on a 1,201-point grid. The reported EIG is the average of the two runs; the KL
discrepancy computed the same way reproduces the coarea values within 3.0e-4 nats, and the two runs
differ by at most 2.6e-4 (KL), 2.1e-4 (area) and 1.7e-4 (Kolmogorov).

**Estimated objectives** (`objectives.py`). At each of the nine angles, for 16,384 and 65,536 training
pairs and each discrepancy: the likelihood kernel with k tuned over {32, ..., 2048} on 4,096 tuning pairs,
and the BA estimator (paper settings, `gooed.estimators.variational.BA_OPTIONS`), both evaluated on 131,072
pairs (stream key `'objective-evaluation-v1'`) with the exact marginal N(0, 1.09). Training and tuning pairs
are the pools of the estimator-accuracy study (`forward_pool(..., 'train' | 'tune')`), shared by all angles,
budgets and discrepancies. The KL BA fits are those of the estimator-accuracy study (torch seed = repetition
seed, discrepancies from `forward_pool`); refitting them here reproduces that study's fits exactly. The area
and Kolmogorov BA seeds are `derived_seed(seed, 'mean-variance-objectives', metric, design_index, budget,
'ba')`. The summary reports, per discrepancy, budget and method, the curves of the three repetitions, their
mean and standard error (plotted), the selected angles and the RMSE over the 27 estimates against the exact
EIGs.

**Reference grid** (`reference_grid_exact.py`, `reference_grid_fit.py`). Prior covariance diag(1.21, 1), so
the parameter and predictive EIGs have the unique maximizer xi = 0; nine references N(m, s^2) with
m in {0, 1, 2} and s in {0.5, 1, 2}; KL discrepancy. Exact curves by coarea quadrature (256, 384, 96,
bound 14; the lower orders 256, 256, 64, bound 12 change them by at most 3.3e-10). Fits: training pairs
4,096 (a prefix) and 16,384, tuning 4,096, evaluation 32,768, all from the streams
`(seed, 'reference-grid', role, 'theta' | 'noise')` and shared by all angles and references; kernel k over
{32, ..., 2048}; BA seed `derived_seed(seed, 'BA', reference_id, design_index, n)`; exact marginal
N(0, a^T Sigma a + 0.09). The summary counts, over 9 references x 3 repetitions, how often each method's
maximizer equals the exact one, and the mean loss in exact EIG of the selected angle.

## Notes

* Some kernel fits select the largest k of the grid (2048); the summaries record how many
  (`kernel_fits_at_grid_end`). The grid is kept as in the paper.
* Runtimes are the wall-clock times recorded in the result files (approximate; see the top-level README).
