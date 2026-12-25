"""Make the experiment-folder helpers importable in the tests.

The scripts in ``experiments/<area>/`` import their shared helpers by module name
(e.g. ``from replicated_setup import ...``), as they do when run from the repository
root. The helper modules have names unique across folders (``thermal_setup``,
``mean_variance_setup``, ``replicated_setup``); script names such as ``summarize``
repeat between folders, so the tests import only uniquely named modules.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in ('experiments/estimator_accuracy', 'experiments/replicated_linear_gaussian'):
    path = str(ROOT/folder)
    if path not in sys.path:
        sys.path.insert(0, path)
