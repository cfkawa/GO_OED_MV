# Linear-Gaussian example (Section 4.2)

These scripts produce the exact information quantities of the linear-Gaussian example, the figure
"Linear-Gaussian example" (`linear-gaussian-mechanism.pdf`), and the check of the forward-simulation estimators
reported at the end of Section 4.2 and in the appendix section "Linear-Gaussian settings and checks".

Run from the repository root with

    export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

## Scripts, in run order

| Step | Command (paper settings) | Output | Supports | Runtime (one core) |
|---|---|---|---|---|
| 1 | `python experiments/linear_gaussian/exact_values.py` | `results/linear_gaussian/exact.json` | Section 4.2 numbers (1.247, 0.947, 1.212, 0.035, 0.265, 0.494 → 0.702, 0.940, 0.032; posterior SDs 0.40, 0.31, 1.01 and prior SD 1.04; optima 0 and π/8) | 6 s |
| 2 | `python figures/linear_gaussian_mechanism.py` | `figures/output/linear-gaussian-mechanism.pdf` (and `.png`) | Figure "Linear-Gaussian example" | 2 s |
| 3 | `python experiments/linear_gaussian/forward_check.py --repetition R` for R = 0, 1, 2 (seeds 982417, 1082420, 1182423) | `results/linear_gaussian/forward_check/repeat-R.json` | Forward-estimator check (Section 4.2, appendix) | 6 min per repetition |
| 4 | `python experiments/linear_gaussian/forward_check_summary.py` | `results/linear_gaussian/forward_check_summary.json` and a printed table | "differ from the exact EIG by at most 0.0062 nats", "mean conditional KL gaps are at most 0.0021 nats", "from 0.0037 to 0.0021 nats" | under 1 s |

Runtimes are approximate (see the top-level README). The three repetitions are independent and can run in
parallel. Each script refuses to overwrite an existing result unless `--overwrite` is given;
`forward_check.py --quick` runs tiny budgets (a few seconds) and writes to `work/quick/`.

## What is computed

`exact_values.py` uses `gooed.exact.linear_gaussian`. The parameter and signed-discrepancy EIGs are closed
forms in the posterior covariance C_xi; the predictive EIG equals the signed one. The KL-discrepancy EIG
I(|S|; Y) is a Riemann sum on a 1401 × 1201 grid of (S, Y) over ±7 standard deviations; these are the values
quoted in Section 4.2. At the nine candidates the file also holds the Gauss-Hermite values of order 1,024
(the reference of the forward-estimator check); the two agree to within 6e-9. The figure is drawn from the
same file: the curves on a one-degree grid, the candidate values, and the prior and posterior covariances
behind the 95% regions (chi-square quantile 5.991). No random numbers are used.

`forward_check.py` fits the likelihood kernel and BA at the angles 0, 0.5 and π/2 for the signed and KL
discrepancies. Settings:

* pools of 65,536 training, 4,096 tuning and 65,536 evaluation pairs from the streams
  `(seed, role, 'theta')` and `(seed, role, 'noise')` with roles `train`, `tune`, `eval` (no model name in the
  key); the 16,384-pair fits use the first 16,384 training pairs;
* the exact learning marginal N(0, a(xi)^T C0 a(xi) + 0.3^2), so the error comes from the conditional density
  alone; the exact conditional density gives the mean conditional KL gap E[log p(Y|Z) − log q(Y|Z)];
* kernel: k tuned over {32, 64, ..., 2048} by mean tuning log likelihood (no kernel mixture in this check);
* BA: the paper's settings (`gooed.estimators.variational.BA_OPTIONS`) with network seed equal to the
  repetition seed;
* exact EIG: closed form (signed) or Gauss-Hermite quadrature of order 1,024 (KL; changing to order 512
  moves it by at most 1.3e-7).

`forward_check_summary.py` averages the per-fit mean gaps over the three angles and three repetitions for each
discrepancy, training size and estimator; the paper quotes the largest of these averages (0.0037 at 16,384 and
0.0021 at 65,536 training pairs, both from the kernel with the KL discrepancy) and the largest single
|estimate − exact EIG| at 65,536 training pairs (0.0062, kernel, KL, angle 0.5, repetition 2).
