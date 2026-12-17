"""Constraints on parameter combinations.

A constraint says which parameter sets are valid. It can be:

* a callable ``f(ps: ParameterSet) -> bool``, evaluated one row at a time;
* a :class:`Constraint` with ``vectorized=True``, whose callable receives a
  whole batch as a ``pandas.DataFrame`` and returns a boolean array (much
  faster for large batches);
* an expression string such as ``"g_Na > 2 * g_K"`` (see
  :mod:`jscip.expressions`), which is vectorized and can be serialized.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Any

import numpy as np

from ._batch import Batch
from .expressions import Expression

ConstraintLike = Callable[..., Any] | str


class Constraint:
    """A constraint, optionally vectorized over a batch.

    Args:
        function: A callable or an expression string.
        vectorized: If ``True``, ``function`` takes a ``DataFrame`` (one row
            per parameter set) and returns one bool per row. Expression
            strings are always vectorized.
        name: Optional label used in error messages.
    """

    def __init__(
        self,
        function: ConstraintLike,
        vectorized: bool = False,
        name: str | None = None,
    ) -> None:
        if isinstance(function, str):
            expr = Expression(function)
            self.expression: str | None = expr.source
            self.function: Callable[..., Any] = expr
            self.vectorized = True
        else:
            if not callable(function):
                raise ValueError("Constraint must be a callable function or a string.")
            self.expression = None
            self.function = function
            self.vectorized = bool(vectorized)
        self.name = name or self.expression or getattr(function, "__name__", "")

    def __repr__(self) -> str:
        label = repr(self.expression) if self.expression else self.name
        return f"Constraint({label}, vectorized={self.vectorized})"

    def __call__(self, ps: Any) -> bool:
        """Evaluate on one parameter set."""
        return bool(self.function(ps))

    def evaluate(
        self, batch: Batch, order: list[str], scope: Collection[str] | None = None
    ) -> np.ndarray:
        """Evaluate on a batch and return a boolean mask (one per row)."""
        n = len(batch)
        try:
            if isinstance(self.function, Expression):
                result: Any = self.function.evaluate_batch(batch.columns, n, scope)
            elif self.vectorized:
                result = self.function(batch.frame(order))
            else:
                result = [_check_bool(self.function(ps)) for ps in batch.rows(order)]
        except KeyError as e:
            key = e.args[0] if e.args else None
            if isinstance(key, str) and key not in batch.columns:
                raise KeyError(
                    f"Constraint {self!r} uses {key!r}, which is not a parameter "
                    "in the bank."
                ) from e
            raise
        mask = np.asarray(result)
        if mask.shape == ():
            mask = np.full(n, bool(mask))
        if mask.shape != (n,):
            raise ValueError(
                f"Constraint {self!r} returned shape {mask.shape}, expected ({n},)."
            )
        return mask.astype(bool)

    def violation(
        self, batch: Batch, order: list[str], scope: Collection[str] | None = None
    ) -> np.ndarray:
        """Violation amount per row; ``<= 0`` exactly where :meth:`evaluate` holds."""
        ok = self.evaluate(batch, order, scope)
        if not isinstance(self.function, Expression):
            return np.where(ok, 0.0, 1.0)
        with np.errstate(invalid="ignore"):  # inf - inf is handled below
            raw = self.function.violation_batch(batch.columns, len(batch), scope)
        # A strict "a < b" at a == b has amount 0 but is violated, so use the
        # smallest positive float there. Undefined (NaN) amounts are inf.
        raw = np.asarray(raw, dtype=float)
        bad = np.where(np.isnan(raw), np.inf, np.maximum(raw, np.finfo(float).tiny))
        good = np.where(np.isnan(raw), 0.0, np.minimum(raw, 0.0))
        return np.where(ok, good, bad)


def _check_bool(value: Any) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError("Constraint function must return a boolean value.")
    return bool(value)


def as_constraint(c: Any) -> Constraint:
    """Wrap a callable or expression string as a :class:`Constraint`."""
    if isinstance(c, Constraint):
        return c
    return Constraint(c)
