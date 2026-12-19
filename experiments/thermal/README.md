# Thermal example (Section 4.4)

Scripts for the thermal example with fixed and prospective references: exact EIGs by quadrature
(Version I and Version II), kernel-mixture estimates for shifted references and for the predictive
target, the prospective (Version II) estimator runs, and the summary of every thermal number in
Section 4.4, the thermal appendix and the conclusion. The estimator-accuracy runs of the thermal model
(Section 4.5 table) are in `experiments/estimator_accuracy/`.

Run every command from the repository root with

```
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

The quadrature is in `src/gooed/exact/thermal.py`; settings shared by the forward-simulation scripts
(banks, random streams, Version II budgets) are in `thermal_setup.py`. Every script has `--output` and
`--overwrite`, and every script except `summary.py` (which takes about a second) has `--quick` (small
budgets, output under `work/quick/thermal/`); the scripts with three repetitions take `--repetition` (one
or more indices, default `0 1 2`, one result file per repetition; the repetitions can run as separate
processes).

## Scripts, in run order

| Script | Produces | Supports | Runtime (1 core) |
|---|---|---|---|
| `exact.py` | `results/thermal/exact.json` | exact parameter, predictive and validation EIGs of the nine candidates for reference shifts 0, 20, 50 degC: 1.277 / 0.069, 1.158 / 0.312, 0.042, gains 0.2425 / 0.2777 / 0.3232; Figure thermal-mechanism (a); exact values of the estimator-accuracy table | 21 s |
| `exact_version2.py` | `results/thermal/exact_version2.json` | exact prospective EIG (0.363) and representative-reference EIG (0.255), both maximized at (50 mm, 357.6 s); reference-mean grid covering 99.98%; Figure thermal-version2 (exact markers); with `--window-mass` also the prior mass of F outside the quadrature window (a diagnostic, not in the shipped file) | 11 min |
| `exact_refinement.py` | `results/thermal/exact_refinement.json` | quadrature changes by less than 1e-4 nats under grid refinement and a halved reference-mean step | 14 min |
| `realized_information.py` | `results/thermal/realized_information.json` | 96% of prior-predictive outcomes give more discrepancy information at the validation optimum; Figure thermal-mechanism (b)-(d) | 20 s |
| `shifted_references.py` | `results/thermal/shifted_references/repeat-{0,1,2}.json` | kernel-mixture gains 0.241, 0.278, 0.324 (appendix: 0.2414 +- 0.0018, 0.2778 +- 0.0019, 0.3242 +- 0.0018) and RMSEs of at most 0.0050 for the shifted references and the predictive target | 4-8 min per repetition |
| `prospective.py` | `results/thermal/prospective/repeat-{0,1,2}.json` | prospective and representative kernel-mixture estimates with 64 scenarios: selections [7, 7, 7], within 0.003 nats of the exact values; Figure thermal-version2 (a), (b) | 8-14 min per repetition |
| `prospective_refinement.py` | `results/thermal/prospective_refinement/repeat-{0,1,2}.json` | training refinement 0.354 -> 0.366 at the validation optimum, ordering of the three designs kept; Figure thermal-version2 (c) | 7-11 min per repetition |
| `prospective_ba.py` | `results/thermal/prospective_ba/repeat-{0,1,2}.json` | BA exceeds the kernel mixture by 0.0049 nats on average | 9-10 min per repetition |
| `summary.py` | `results/thermal/summary.json` (and a printed table) | every thermal number of Section 4.4, the appendix and the conclusion, including the fixed-reference estimates 0.306 / 0.309 from `results/estimator_accuracy/thermal/` | 1 s |

`exact_refinement.py` and `realized_information.py` read `exact.json` (and `exact_version2.json`);
`summary.py` reads all results. The figures are drawn by `figures/thermal_mechanism.py` (from
`exact.json` and `realized_information.json`) and `figures/thermal_version2.py` (from
`exact_version2.json`, `prospective/` and `prospective_refinement/`).

## Commands with the paper's settings

```
python experiments/thermal/exact.py
python experiments/thermal/exact_version2.py
python experiments/thermal/exact_refinement.py
python experiments/thermal/realized_information.py
python experiments/thermal/shifted_references.py             # seeds 11973287 + 100003 r, r = 0, 1, 2
python experiments/thermal/prospective.py                    # seeds 7241983 + 100003 r
python experiments/thermal/prospective_refinement.py         # same seeds as prospective.py
python experiments/thermal/prospective_ba.py                 # same seeds as prospective.py
python experiments/thermal/summary.py
python figures/thermal_mechanism.py
python figures/thermal_version2.py
```

Settings (also recorded in each result file):

- Quadrature: (k, f) grid 400 x 1,701 (k over +-7 prior SDs, f = mu_ref + r with r in [-500, 1200] degC),
  c_v inverted on 6,000 points, y grid spacing 0.25 degC on [-60, 960), noise kernel to +-80 degC. The
  prior weights are renormalized on the f window; the prior mass of F outside it is below 1e-8 for the fixed
  references and grows to 1.1e-3 at the largest Version II reference mean (1160 degC), whose quadrature weight
  is 6e-5, so the prospective EIG is unaffected (`gooed.exact.thermal.kf_grid`).
  Version II: reference means 540:10:1160 degC, sample-mean density from a 400 x 3,401 grid.
- Shifted references: banks of 65,536 training, 4,096 tuning and 32,768 evaluation pairs; 16,384 Sobol
  points for the marginal; all 65,536 training pairs are used.
- Version II: 64 scenarios of 30 validation observations; 16,384 training, 1,024 tuning and 8,192
  evaluation pairs at every design (prefixes of banks of 65,536 / 4,096 / 32,768 draws); 4,096 Sobol
  points; the training refinement refits with 4,096 and 65,536 training pairs at designs 1, 4, 7.
- Kernel tuning in these runs: k in {128, 512, 2048}, extended to 4,096 and 8,192 and then to the full
  training bank while the largest value is selected; alpha in {1e-6, 1e-4, 1e-3, 0.01, 0.05}.
- BA check of Version II: 16,384 training and 4,096 tuning pairs, 12 components, two hidden layers of
  32 units, Adam with minibatches of 256 and learning rate 1e-3 for 400 epochs without early stopping
  (the main BA runs of the estimator-accuracy study use minibatches of 512, learning rate 0.002 and
  patience 60).
- Figure thermal-mechanism: 1,000 prior-predictive outcomes (seed 20261101), exact posteriors on a
  281 x 281 (k, c_v) grid and on a coarser 200 x 851 (k, f) grid.

Runtimes are the wall-clock times recorded in the result files (approximate; see the top-level README).
The figure scripts take a few seconds each.
