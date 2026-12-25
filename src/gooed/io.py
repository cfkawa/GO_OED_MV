"""Result files, design lists and summary statistics.

Scripts write compact JSON (settings and the values needed downstream);
``write_json`` replaces a file atomically and refuses to overwrite an existing
result unless asked to. Library module used by every script.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np


def repo_root() -> Path:
    """Root of the repository (the folder that contains ``src/``)."""
    return Path(__file__).resolve().parents[2]


def to_jsonable(obj):
    """Convert NumPy values to plain Python; non-finite floats become None."""
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path, data, overwrite: bool = False) -> Path:
    """Write ``data`` as indented JSON, atomically (temporary file + rename)."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f'{path} exists; pass overwrite=True (--overwrite) to replace it.')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, suffix='.tmp') as stream:
        json.dump(to_jsonable(data), stream, indent=2, allow_nan=False)
        stream.write('\n')
        temporary = stream.name
    # Temporary files are private (0600); give the result the usual permissions.
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(temporary, 0o666 & ~umask)
    os.replace(temporary, path)
    return path


def read_json(path):
    return json.loads(Path(path).read_text())


def load_designs(path) -> np.ndarray:
    """Candidate designs from a JSON file with a ``designs`` list (one row per design)."""
    return np.asarray(read_json(path)['designs'], dtype=float)


def summary_stats(values) -> dict:
    """Mean, standard error, size, range and tail quantiles of per-sample values.

    The mean of the per-sample estimator values is the EIG estimate; the SE
    covers evaluation-sample variability only.
    """
    v = np.asarray(values, dtype=float)
    if not np.isfinite(v).all() or v.size < 2:
        raise FloatingPointError('Nonfinite or undersized sample.')
    return dict(mean=float(v.mean()), se=float(v.std(ddof=1)/np.sqrt(len(v))), n=len(v),
                minimum=float(v.min()), maximum=float(v.max()),
                quantiles={str(q): float(np.quantile(v, q)) for q in [.001, .01, .5, .99, .999]})
