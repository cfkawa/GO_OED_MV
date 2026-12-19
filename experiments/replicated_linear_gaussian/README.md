# Replicated linear-Gaussian example (Section 4.5, vector learning observations)

These scripts produce the results of the paragraph "Vector learning observations" of Section 4.5 and the
appendix section "Replicated learning observations": the linear-Gaussian example of Section 4.2 with
n = m ∈ {1, 4, 16, 64} replicate learning observations, where the forward-simulation estimators receive
either the vector Y ∈ R^m or its mean.

Run from the repository root with

    export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

## Scripts, in run order

| Step | Command (paper settings) | Output | Supports | Runtime (one core) |
|---|---|---|---|---|
| 1 | `python experiments/replicated_linear_gaussian/run.py --repetition R --m M --input I` for R = 0, 1, 2 and (M, I) in (1, vector), (4, vector), (4, mean), (16, vector), (16, mean), (64, vector), (64, mean): 21 jobs | `results/replicated_linear_gaussian/estimators/rR-mM-I.json` | kernel, kernel-mixture and BA RMSEs; selection of the optimum | per job: m = 1 vector about 9 min; m = 4 vector 33-36 min, mean 8-9 min; m = 16 vector 85-86 min, mean 17-19 min; m = 64 vector 4.0-4.2 h, mean 18-21 min |
| 2 | `python experiments/replicated_linear_gaussian/run_full_covariance.py --repetition R --m M` for R = 0, 1, 2 and M = 4, 16, 64 (optionally split with `--angle-index A --metric {signed,kl}`; 162 fits in all) | `results/replicated_linear_gaussian/full_covariance/rR-mM-aA-<metric>.json` | full-covariance BA RMSEs (0.035 at n = 16, 0.21 at n = 64) | per fit, on average: 42 s (m = 4), 9 min (m = 16), 1.8 h (m = 64) |
| 3 | `python experiments/replicated_linear_gaussian/summarize.py` | `results/replicated_linear_gaussian/summary.json` and a printed table | every number of the paragraph (see below) | about 1 s |

All jobs are independent and can run in parallel. The runtimes in the table are the wall-clock times recorded
in the result files (approximate; see the top-level README); they add up to about 21 CPU hours for step 1 and
108 CPU hours for step 2, dominated by the BA fits at m = 64. Each script refuses to overwrite an existing
result unless `--overwrite` is given; `--quick` runs tiny budgets (a few seconds) and writes to `work/quick/`.

**Result files.** The m = 16 and m = 64 result files (12 estimator jobs and 108 full-covariance fits, about 125
CPU hours) are stored results of the original computation with identical settings, in the format written by
these scripts. They were not rerun for this release; they carry a short `note` field, and their timing fields
are those of that computation. The m = 1 and m = 4 jobs (9 estimator jobs and 54 full-covariance fits) were
rerun with this code and match their stored values exactly.

## What is computed

`replicated_setup.py` holds the settings and the shared setup:

* seeds 731905 + 100003 r for repetitions r = 0, 1, 2; pools of 65,536 training, 4,096 tuning and 65,536
  evaluation pairs from the streams `(seed, role, 'theta')` and `(seed, role, 'noise')` with roles `train`,
  `tune`, `eval` (no model name in the key);
* the noise is drawn for 64 replicates and the first m columns are used, so all m and both inputs share
  their draws; the mean input is Ybar = a(xi)^T theta + 0.3 · mean of the m noise draws, with noise SD
  0.3/sqrt(m);
* the nine angles linspace(0, π/2, 9) and the signed and KL discrepancies of Section 4.2;
* the exact EIG is that of the scalar example with noise SD 0.3/sqrt(m): closed form (signed) or
  Gauss-Hermite quadrature of order 1,024 (KL);
* the marginal r(y) is the equal-weight mixture of the (product) learning likelihoods over 16,384 scrambled
  Sobol prior points (seed from the stream `(seed, 'marginal')`); the exact Gaussian densities enter only the
  diagnostics (mean conditional KL gaps, marginal error).

`run.py` (one job = repetition, m, input) tunes the kernel's k over {32, ..., 2048} and the mixture weight over
{1e-6, 1e-4, 1e-3, 0.01, 0.05} on the tuning pairs; for the vector input the kernel weights multiply
m-dimensional isotropic Gaussian likelihoods. BA uses the paper's settings; for the vector input its mixture
components have diagonal covariance in R^m. The BA network seed is drawn from the stream
`(seed, 'ba', angle, metric, m, input key)` with input key `'vector'` or `'scalar'` (the mean input). The mean
input was not run at m = 1, where it equals the vector input; the summary uses the vector job for both.

`run_full_covariance.py` refits BA on the vector input with full-covariance components
(`full_covariance_ba.py`), with the same pools, marginal and network seeds as the diagonal BA. The network
outputs a lower-triangular factor of each component's precision; it is trained in float32 and evaluated in
float64.

`summarize.py` computes, for each input, m and discrepancy, the RMSE of each estimator against the exact EIG over
the nine angles and three repetitions, the mean conditional KL gap, and the number of repetitions in which the
estimator selects the exact optimum (π/8). The paper reports the larger of the signed and KL RMSEs
(`larger_rmse` in the summary):

| Paper (Section 4.5) | Summary key | Value |
|---|---|---|
| kernel about 0.002 at n = 1 and 0.02 at n = 64 | `paper_numbers.kernel_n1`, `kernel_n64` | 0.0024, 0.0222 |
| kernel mixture 0.010 at n = 64, about half the kernel | `kernel_mixture_n64`, `kernel_mixture_over_kernel_n64` | 0.0100, 0.45 |
| BA on the mean below 0.008 at every n | `ba_mean_max_over_n` | 0.0077 (n = 64) |
| BA on the vector 0.11 at n = 16 and 1.25 at n = 64 | `ba_vector_n16`, `ba_vector_n64` | 0.110, 1.248 |
| full-covariance BA 0.035 at n = 16 and 0.21 at n = 64 | `full_covariance_ba_n16`, `full_covariance_ba_n64` | 0.0353, 0.209 |
| kernel RMSEs at n = 16 and 64 | `kernel_n16`, `kernel_n64` | 0.0085, 0.0222 |
| about four and ten times the kernel RMSEs | `full_covariance_over_kernel_n16`, `_n64` | 4.2, 9.4 |
| kernel estimates identical for the two inputs | `kernel_vector_minus_mean_max_abs` | 6e-15 |
| every estimator selects the exact optimum in every repetition | `every_estimator_selects_optimum_in_every_repetition` | true |
| the gap between the two best designs grows with n | `exact_gap_two_best_designs` | 0.065/0.052 (n = 1) to 1.26/1.19 (n = 64), signed/KL |
