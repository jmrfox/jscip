"""ParameterSet class for jscip.

This module defines the ParameterSet class, which represents a single
configuration of parameters.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _format_float(x: Any) -> str:
    """Six significant digits, keeping a decimal point on whole floats."""
    text = f"{float(x):.6g}"
    if text.lstrip("-").isdigit():
        text += ".0"
    return text


def _format_value(value: Any) -> str:
    """One value of a parameter set as text, readable at any magnitude."""
    if isinstance(value, (float, np.floating)):
        return _format_float(float(value))
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f":
            return np.array2string(
                value, separator=", ", formatter={"float_kind": _format_float}
            )
        return np.array2string(value, separator=", ")
    return str(value)


class ParameterSet(pd.Series):
    """A single parameter configuration with scalar and/or vector values.

    This is a thin wrapper around ``pandas.Series`` used to represent a single
    instance of parameters, typically produced by sampling a ``ParameterBank``.
    It can store both scalar values (from ``IndependentScalarParameter`` or
    ``DerivedScalarParameter``) and vector values (from
    ``IndependentVectorParameter`` as numpy arrays). It preserves the canonical
    parameter ordering maintained
    by the bank when reindexed via ``ParameterBank.order``.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

    def __repr__(self) -> str:
        # pandas prints an object-dtype Series with a fixed number of
        # decimals, so 1e-9 S shows as 0.0. Format each value ourselves.
        if self.empty:
            return f"ParameterSet({super().__repr__()})"
        shown = pd.Series(
            [_format_value(v) for v in self.values], index=self.index, dtype=object
        )
        footer = f"dtype: {self.dtype}"
        if self.name is not None:
            footer = f"Name: {self.name}, {footer}"
        return f"ParameterSet({shown.to_string()}\n{footer})"

    def group(self, name: str) -> ParameterSet:
        """The values of group ``name``, keyed by their names within it.

        For ``ps`` with ``"soma.gNa"`` and ``"soma.gK"``, ``ps.group("soma")``
        has ``"gNa"`` and ``"gK"``, so ``build_soma(**ps.group("soma"))``
        reads naturally. Groups nest: ``ps.group("dend.Ih")``.

        Raises:
            KeyError: If no value is in the group.
        """
        prefix = name + "."
        data = {
            str(k)[len(prefix) :]: v
            for k, v in self.items()
            if str(k).startswith(prefix)
        }
        if not data:
            raise KeyError(f"No values in group {name!r}.")
        return ParameterSet(data, dtype=object)

    def satisfies(self, constraint: Callable[[ParameterSet], bool]) -> bool:
        """Evaluate a boolean constraint on this instance.

        Args:
            constraint: A callable ``f(ps: ParameterSet) -> bool``.

        Returns:
            bool: True if the constraint is satisfied, otherwise False.

        Raises:
            ValueError: If ``constraint`` is not callable or does not return a
                boolean-like value.
        """
        if not callable(constraint):
            raise ValueError("Constraint must be a callable function.")
        result = constraint(self)
        if not isinstance(result, (bool, np.bool_)):
            raise ValueError("Constraint function must return a boolean value.")
        return result

    def copy(self, deep: bool = True) -> ParameterSet:
        """Return a copy of this parameter set.

        Args:
            deep: Whether to perform a deep copy (default: True).

        Returns:
            ParameterSet: A new instance with the same values.

        Note:
            Numpy arrays are always deep copied to prevent unintended mutations,
            regardless of the deep parameter.
        """
        # Deep copy any numpy arrays to prevent shared references
        data = {}
        for key, value in self.items():
            if isinstance(value, np.ndarray):
                data[key] = value.copy()
            else:
                data[key] = value
        result = ParameterSet(data, dtype=self.dtype)
        logger.debug("Copied ParameterSet: %s", result)
        return result

    def reindex(self, new_index: Sequence[str]) -> ParameterSet:
        """Reindex this instance to a new sequence of parameter names.

        Args:
            new_index: Iterable of parameter names specifying the new order.

        Returns:
            ParameterSet: A new instance with the requested index.

        Raises:
            ValueError: If ``new_index`` is not a list or tuple.
        """
        if not isinstance(new_index, (list, tuple)):
            raise ValueError("New index must be a list or tuple of parameter names.")
        new_series = super().reindex(new_index)
        result = ParameterSet(new_series)
        logger.debug("Reindexed ParameterSet: %s", result)
        return result
