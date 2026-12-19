# Ten-parameter nonlinear example (Section 4.5 and appendix)

The ten-parameter example uses the estimator-comparison driver of `experiments/estimator_accuracy/` and adds
one summary script here. The model, prior, reference and design bounds are in `gooed.models`
(`make_model('ten_dimensional')`, configuration seed 265); the ten candidate designs (nine Latin-hypercube points
drawn from the stream `named_rng(246810, 'ten_dimensional', 'designs')` and the midpoint of the design box) are
stored in `data/ten_parameter_candidates.json`.

Run from the repository root with

    export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

## Scripts, in run order

| Step | Command (paper settings) | Output | Runtime (one core) |
|---|---|---|---|
| 1 | `python experiments/estimator_accuracy/run_study.py --model ten_dimensional --repetition R` for R = 0, 1, 2 (seeds 3518279, 3618282, 3718285; independent, can run in parallel) | `results/ten_parameter/repeat-R.json` | 22-23 min per repetition |
| 2 | `python experiments/ten_parameter/summarize.py` | `results/ten_parameter/summary.json` and the printed numbers | about 1 s |

Runtimes are approximate (see the top-level README). `--quick` (step 1) runs tiny budgets into
`work/quick/ten_parameter/`, and `python experiments/ten_parameter/summarize.py --quick` summarizes the quick
repetitions that exist into `work/quick/ten_parameter/summary.json`.

## What each run computes

For every candidate and budget level of the appendix budget table (the posterior warmup is doubled in this
example, 1,024 and 4,096 iterations):

* likelihood kernel, kernel mixture and BA estimates; the kernel's neighbor count is tuned over
  k in {32, ..., 512} (the "initial" search of the paper);
* the posterior Monte Carlo estimator with KDEs of Z and sqrt(Z) at the small and medium budgets;
* at the large budget, the kernel and kernel mixture retuned over k in {128, 256, ..., 8192} with all simulated
  samples unchanged (same training, tuning and evaluation pairs and the same Sobol marginal). If 8,192 is
  selected, 16,384 and 32,768 are tried as well; the two fits of the paper that select 8,192 keep it. Paired
  differences on the evaluation pairs (wider minus initial kernel, kernel minus BA with both searches, kernel
  mixture minus BA) are stored with each cell;
* at the medium budget for designs 0 and 9, the KDE estimator applied to independent posterior draws from prior
  rejection sampling, for the same learning outcomes and prior bank. The proposal cap is 4,000,000 per outcome:
  one outcome of repetition 1, design 9 needs 2,260,992 proposals, while all other outcomes need fewer than
  1.6 million. (The rejection draws are taken outcome by outcome from one named stream, so the cap does not
  change any completed outcome.)

## Numbers produced by `summarize.py`

* Candidate selected by every forward-simulation estimator at every budget, and by the posterior estimator in
  both coordinates at the medium budget (candidate 8 in all three repetitions).
* At that candidate, the large-budget BA estimate (0.785 +- 0.012 nats) and the wider-grid kernel estimate
  (0.779 +- 0.012), with standard errors across the three repetitions.
* Averaged over the ten candidates (within each repetition, then across repetitions): kernel minus BA with the
  initial search (-0.0353) and the wider search (-0.0071 +- 0.0012), and kernel mixture minus BA with the wider
  search (-0.0058 +- 0.0002).
* Selected neighbor counts: the initial search selects 512 in every medium and large cell; the wider search
  selects 1,024 (2 fits), 2,048 (7), 4,096 (19) and 8,192 (2).
* Flagged MCMC outcomes (all of them at both budgets) and the shifts of the posterior estimates when MCMC is
  replaced by independent draws (sqrt(Z): +0.071 and +0.090 nats at designs 0 and 9).

No exact EIG is available for this example; these are comparisons between estimators and refinements.
