"""Settings and helpers shared by the mean-and-variance scripts (Section 4.3).

Imported by the scripts in this folder (as ``mean_variance_setup``); nothing to run.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from gooed.io import repo_root

RESULTS = repo_root()/'results'/'mean_variance'
QUICK = repo_root()/'work'/'quick'/'mean_variance'

# Reference grid (Section 4.3, "Dependence on the validation reference"):
# prior covariance diag(1.21, 1) and nine Gaussian references, means {0, 1, 2}
# times SDs {0.5, 1, 2}, in this order. The ids are part of the BA seed keys.
GRID_PRIOR_SD = np.array([1.1, 1.])
GRID_REFERENCES = [dict(id=f'm{m:g}-sd{s:g}', mean=float(m), sd=float(s))
                   for m in [0, 1, 2] for s in [.5, 1, 2]]
GRID_SEED = 6301709


def output_path(given, name: str, quick: bool = False) -> Path:
    """``given`` if set, else ``results/mean_variance/<name>`` (``work/quick/...`` for --quick)."""
    if given:
        return Path(given)
    return (QUICK if quick else RESULTS)/name


def summary_repetitions(name: str, count: int | None, quick: bool) -> list[int]:
    """Repetitions read by a ``summarize`` stage.

    ``count`` repetitions if given; otherwise 0, 1, 2 for the paper's results,
    or, with ``--quick``, those of 0, 1, 2 whose file ``<name>/repeat-<r>.json``
    exists under work/quick/mean_variance/.
    """
    if count is not None:
        return list(range(count))
    if not quick:
        return [0, 1, 2]
    found = [r for r in range(3) if output_path(None, f'{name}/repeat-{r}.json', quick=True).exists()]
    if not found:
        raise SystemExit(f'No quick repetitions in {QUICK/name}; run the fit stage with --quick first.')
    return found


def between_repetition_sd(values) -> np.ndarray:
    """SD across repetitions (axis 0) with ddof 1; NaN when there is a single repetition."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return np.full(values.shape[1:], np.nan)
    return values.std(axis=0, ddof=1)


def estimate_stats(values) -> dict:
    """Mean, SE, SD, size and range of per-pair estimator values (the mean is the EIG estimate)."""
    v = np.asarray(values, dtype=float)
    if not np.isfinite(v).all():
        raise FloatingPointError('Nonfinite estimator values.')
    return dict(mean=float(v.mean()), se=float(v.std(ddof=1)/np.sqrt(len(v))), sd=float(v.std(ddof=1)),
                n=len(v), minimum=float(v.min()), maximum=float(v.max()))
