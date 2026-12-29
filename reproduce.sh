#!/usr/bin/env bash
# Reproduce the numerical results of "Bayesian Goal-Oriented Optimal Experimental Design for Reducing
# Uncertainty in Model Validation".
#
# Usage (from anywhere; the script changes to the repository root):
#
#   bash reproduce.sh                              (a) tests and (b) summaries and figures from the shipped
#                                                  results; under a minute
#   bash reproduce.sh tests                        (a) only
#   bash reproduce.sh summaries                    (b) only
#   bash reproduce.sh linear_gaussian              (c) full rerun of one example, then its summaries and figures
#   bash reproduce.sh mean_variance                    (also: thermal, estimator_accuracy, ten_parameter,
#   bash reproduce.sh replicated_linear_gaussian        replicated_linear_gaussian)
#   bash reproduce.sh all                          (a), then (c) for every example in order, then (b)
#
# Section (c) recomputes the result files under results/ and replaces them (--overwrite); with the pinned
# versions in requirements.txt the new files reproduce the shipped estimates and counts exactly, and differ
# only in timing fields and, in the estimator-accuracy files, the added cache-accounting fields. The times in
# the comments are the single-core wall-clock times recorded in the result files (approximate; see README.md).
# The repetitions R = 0, 1, 2 are independent: to use several cores, run the commands of a function in separate
# shells. Set PYTHON to choose the interpreter (default: python).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PYTHON:-python}
REPETITIONS="0 1 2"

run() {
    echo "+ $*"
    "$@"
}

# ---------------------------------------------------------------------------------------------------------
# (a) Tests (about 10 s)
# ---------------------------------------------------------------------------------------------------------
tests() {
    run "$PY" -m pytest -q
}

# ---------------------------------------------------------------------------------------------------------
# (b) Summaries and figures from the shipped results (about 30 s)
# The summaries are written to work/summaries/ and compared with the shipped files in results/ (timing
# fields ignored); the figures are redrawn into figures/output/.
# ---------------------------------------------------------------------------------------------------------
figures() {
    run "$PY" figures/linear_gaussian_mechanism.py
    run "$PY" figures/mean_variance_objectives.py
    run "$PY" figures/reference_grid_optima.py
    run "$PY" figures/reference_grid_estimators.py
    run "$PY" figures/thermal_mechanism.py
    run "$PY" figures/thermal_version2.py
}

compare_with_shipped() {
    # Arguments: pairs of (new file, shipped file).
    "$PY" - "$@" <<'EOF'
import json
import sys


def strip(x):
    """Drop timing fields, which differ between runs."""
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k != 'seconds' and not k.endswith('_seconds')}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


args, failed = sys.argv[1:], 0
for new, shipped in zip(args[::2], args[1::2]):
    with open(new) as f, open(shipped) as g:
        same = strip(json.load(f)) == strip(json.load(g))
    print(f'{"same as shipped" if same else "DIFFERS from shipped"}: {shipped}')
    failed += not same
sys.exit(1 if failed else 0)
EOF
}

summaries() {
    local out=work/summaries
    mkdir -p "$out"
    run "$PY" experiments/linear_gaussian/forward_check_summary.py --output "$out/linear_gaussian_forward_check.json" --overwrite
    run "$PY" experiments/mean_variance/objectives.py summarize --output "$out/mean_variance_objectives.json" --overwrite
    run "$PY" experiments/mean_variance/reference_grid_fit.py summarize --output "$out/mean_variance_reference_grid.json" --overwrite
    run "$PY" experiments/thermal/summary.py --output "$out/thermal.json" --overwrite
    run "$PY" experiments/estimator_accuracy/summarize.py --output "$out/estimator_accuracy.json" --overwrite
    run "$PY" experiments/ten_parameter/summarize.py --output "$out/ten_parameter.json" --overwrite
    run "$PY" experiments/replicated_linear_gaussian/summarize.py --output "$out/replicated_linear_gaussian.json" --overwrite
    compare_with_shipped \
        "$out/linear_gaussian_forward_check.json" results/linear_gaussian/forward_check_summary.json \
        "$out/mean_variance_objectives.json" results/mean_variance/objectives.json \
        "$out/mean_variance_reference_grid.json" results/mean_variance/reference_grid_estimates.json \
        "$out/thermal.json" results/thermal/summary.json \
        "$out/estimator_accuracy.json" results/estimator_accuracy/summary.json \
        "$out/ten_parameter.json" results/ten_parameter/summary.json \
        "$out/replicated_linear_gaussian.json" results/replicated_linear_gaussian/summary.json
    figures
}

# ---------------------------------------------------------------------------------------------------------
# (c) Full reruns, one function per example (each replaces its files under results/)
# ---------------------------------------------------------------------------------------------------------

# Section 4.2 and appendix "Linear-Gaussian settings and checks"; about 20 min.
linear_gaussian() {
    run "$PY" experiments/linear_gaussian/exact_values.py --overwrite                  # 6 s
    for r in $REPETITIONS; do
        run "$PY" experiments/linear_gaussian/forward_check.py --repetition "$r" --overwrite   # 6 min each
    done
    run "$PY" experiments/linear_gaussian/forward_check_summary.py --overwrite
    run "$PY" figures/linear_gaussian_mechanism.py
}

# Section 4.3 and appendix "Mean-and-variance settings and checks"; about 3.3 h.
mean_variance() {
    run "$PY" experiments/mean_variance/exact_kl.py --overwrite                        # 1.7 min
    run "$PY" experiments/mean_variance/exact_area_ks.py --overwrite                   # 2 min, 2 GB memory
    for r in $REPETITIONS; do
        run "$PY" experiments/mean_variance/objectives.py fit --repetition "$r" --overwrite   # 36-39 min each
    done
    run "$PY" experiments/mean_variance/objectives.py summarize --overwrite
    run "$PY" experiments/mean_variance/reference_grid_exact.py --overwrite            # 3.6 min
    for r in $REPETITIONS; do
        run "$PY" experiments/mean_variance/reference_grid_fit.py fit --repetition "$r" --overwrite   # 21-34 min each
    done
    run "$PY" experiments/mean_variance/reference_grid_fit.py summarize --overwrite
    run "$PY" figures/mean_variance_objectives.py
    run "$PY" figures/reference_grid_optima.py
    run "$PY" figures/reference_grid_estimators.py
}

# Section 4.4 and appendix "Thermal model and exact calculations"; about 2.1 h. The summary also reads the
# thermal runs of estimator_accuracy (Section 4.4 quotes their large-budget estimates).
thermal() {
    run "$PY" experiments/thermal/exact.py --overwrite                                 # 21 s
    run "$PY" experiments/thermal/exact_version2.py --overwrite                        # 11 min
    run "$PY" experiments/thermal/exact_refinement.py --overwrite                      # 14 min
    run "$PY" experiments/thermal/realized_information.py --overwrite                  # 20 s
    for r in $REPETITIONS; do
        run "$PY" experiments/thermal/shifted_references.py --repetition "$r" --overwrite      # 4-8 min each
        run "$PY" experiments/thermal/prospective.py --repetition "$r" --overwrite             # 8-14 min each
        run "$PY" experiments/thermal/prospective_refinement.py --repetition "$r" --overwrite  # 7-11 min each
        run "$PY" experiments/thermal/prospective_ba.py --repetition "$r" --overwrite          # 9-10 min each
    done
    run "$PY" experiments/thermal/summary.py --overwrite
    run "$PY" figures/thermal_mechanism.py
    run "$PY" figures/thermal_version2.py
}

# Section 4.5 (estimator-accuracy table, cost) and the appendix budget table and mean-and-variance error
# controls; about 2.3 h. Needs results/mean_variance/exact_kl.json and results/thermal/exact.json.
estimator_accuracy() {
    for r in $REPETITIONS; do
        run "$PY" experiments/estimator_accuracy/run_study.py --model mean_variance --repetition "$r" --overwrite  # 19-21 min each
        run "$PY" experiments/estimator_accuracy/run_study.py --model thermal --repetition "$r" --overwrite        # about 20 min each
    done
    run "$PY" experiments/estimator_accuracy/evaluation_refinement.py --overwrite      # 20 min
    run "$PY" experiments/estimator_accuracy/summarize.py --overwrite
    run "$PY" experiments/thermal/summary.py --overwrite
}

# Section 4.5, ten-parameter nonlinear example, and appendix "Ten-parameter model and settings"; about 70 min.
ten_parameter() {
    for r in $REPETITIONS; do
        run "$PY" experiments/estimator_accuracy/run_study.py --model ten_dimensional --repetition "$r" --overwrite  # 22-23 min each
    done
    run "$PY" experiments/ten_parameter/summarize.py --overwrite
}

# Section 4.5, vector learning observations, and appendix "Replicated learning observations"; about 130 CPU
# hours in all (per job: m = 1 vector about 9 min, m = 4 mean 8-9 min, m = 4 vector 33-36 min, m = 16 vector
# 85-86 min, m = 16 and 64 mean 17-21 min, m = 64 vector 4.0-4.2 h; per full-covariance fit on average: 42 s at
# m = 4, 9 min at m = 16, 1.8 h at m = 64).
replicated_linear_gaussian() {
    for r in $REPETITIONS; do
        run "$PY" experiments/replicated_linear_gaussian/run.py --repetition "$r" --m 1 --input vector --overwrite
        for m in 4 16 64; do
            run "$PY" experiments/replicated_linear_gaussian/run.py --repetition "$r" --m "$m" --input vector --overwrite
            run "$PY" experiments/replicated_linear_gaussian/run.py --repetition "$r" --m "$m" --input mean --overwrite
            run "$PY" experiments/replicated_linear_gaussian/run_full_covariance.py --repetition "$r" --m "$m" --overwrite
        done
    done
    run "$PY" experiments/replicated_linear_gaussian/summarize.py --overwrite
}

case "${1:-default}" in
    default) tests; summaries ;;
    tests) tests ;;
    summaries) summaries ;;
    linear_gaussian | mean_variance | thermal | estimator_accuracy | ten_parameter | replicated_linear_gaussian) "$1" ;;
    all)
        tests
        linear_gaussian
        mean_variance
        thermal
        estimator_accuracy
        ten_parameter
        replicated_linear_gaussian
        summaries
        ;;
    *)
        echo "Unknown section '$1'. Use one of: tests, summaries, linear_gaussian, mean_variance, thermal," >&2
        echo "estimator_accuracy, ten_parameter, replicated_linear_gaussian, all (default: tests and summaries)." >&2
        exit 2
        ;;
esac
