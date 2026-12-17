"""Random generator helpers (internal)."""

from __future__ import annotations

import numpy as np

SeedLike = int | np.random.SeedSequence | np.random.Generator | None


def resolve_rng(seed: SeedLike = None, rng: SeedLike = None) -> np.random.Generator:
    """Return a ``numpy.random.Generator`` from ``seed`` or ``rng``.

    Either may be an int, a ``SeedSequence`` or a ``Generator``; give at
    most one. With neither, a fresh unpredictable generator is used.
    """
    if seed is not None and rng is not None:
        raise ValueError("Pass either seed or rng, not both.")
    source = rng if rng is not None else seed
    return np.random.default_rng(source)
