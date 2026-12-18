"""Column-oriented batches of parameter sets (internal).

A :class:`Batch` stores n parameter sets as one NumPy array per parameter:
shape ``(n,)`` for scalars and ``(n, k)`` for vectors. Sampling, derived
values, constraints and ``log_prob`` all work on batches, and convert to
``ParameterSet``/``DataFrame``/array only at the edges.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from .parameter_set import ParameterSet


class Batch:
    """n parameter sets stored column-wise."""

    def __init__(self, columns: dict[str, np.ndarray], n: int) -> None:
        self.columns = columns
        self.n = n

    def __len__(self) -> int:
        return self.n

    def row(self, i: int, order: Iterable[str] | None = None) -> ParameterSet:
        """Row ``i`` as a ``ParameterSet`` with native Python scalars."""
        names = list(self.columns) if order is None else order
        data: dict[str, Any] = {}
        for name in names:
            col = self.columns[name]
            if col.ndim == 2:
                data[name] = col[i].copy()
            else:
                value = col[i]
                # Plain Python scalars; object columns (None) already are.
                data[name] = value.item() if isinstance(value, np.generic) else value
        return ParameterSet(data, dtype=object)

    def rows(self, order: Iterable[str] | None = None) -> list[ParameterSet]:
        names = list(self.columns) if order is None else list(order)
        return [self.row(i, names) for i in range(self.n)]

    def frame(self, order: Iterable[str] | None = None) -> pd.DataFrame:
        """A ``DataFrame``; vector columns hold one array per row."""
        names = list(self.columns) if order is None else list(order)
        data: dict[str, Any] = {}
        for name in names:
            col = self.columns[name]
            if col.ndim == 2:
                series = pd.Series(list(col), dtype=object)
            else:
                series = pd.Series(col)
            data[name] = series
        return pd.DataFrame(data, columns=names, index=pd.RangeIndex(self.n))

    def take(self, mask: np.ndarray) -> Batch:
        cols = {k: v[mask] for k, v in self.columns.items()}
        return Batch(
            cols, int(np.count_nonzero(mask)) if mask.dtype == bool else len(mask)
        )

    @staticmethod
    def concat(batches: list[Batch]) -> Batch:
        names = list(batches[0].columns)
        cols = {k: np.concatenate([b.columns[k] for b in batches]) for k in names}
        return Batch(cols, sum(b.n for b in batches))
