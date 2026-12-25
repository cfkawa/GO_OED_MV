"""Named random-number streams.

Every random quantity in the numerical studies (prior draws, observation noise,
Sobol scrambling seeds, network initialization seeds) is drawn from a stream
identified by a base seed and a tuple of keys, for example
``named_rng(3518279, 'mean_variance', 'train', 'theta')``. The keys are hashed
with SHA-256, so a stream does not depend on Python's hash randomization, on
the order in which streams are created, or on which other streams exist. This
is what makes the training, tuning and evaluation pools common to all designs
(common random numbers) and lets a single study cell be rerun on its own.

The key strings used in the scripts are part of the reproducibility record:
changing a key changes the draws. Repetition r of a study uses the seed
base seed + ``REPETITION_STRIDE`` * r.

Library module, imported by every script; creating a stream takes microseconds.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

REPETITION_STRIDE = 100003
"""Seed offset between repetitions: repetition r uses base seed + 100003 r."""


def named_rng(seed: int, *keys) -> np.random.Generator:
    """Return the NumPy generator for the stream ``(seed, *keys)``.

    Keys may be strings or numbers; they are serialized with ``json.dumps``, so
    ``1`` and ``1.0`` (and ``'1'``) name different streams.
    """
    digest = hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).digest()
    words = np.frombuffer(digest[:16], dtype=np.uint32)
    return np.random.default_rng(np.random.SeedSequence([int(seed), *[int(v) for v in words]]))


def derived_seed(seed: int, *keys) -> int:
    """Draw one integer seed in [1, 2**31 - 1) from the stream ``(seed, *keys)``.

    Used for the scrambled Sobol marginal banks and for per-fit network seeds.
    """
    return int(named_rng(seed, *keys).integers(1, 2**31 - 1))
