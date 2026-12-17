"""Safe arithmetic expressions for derived parameters and constraints.

Derived parameters and constraints are usually Python callables, which cannot
be saved to a file. As an alternative they can be written as a short
expression string such as ``"g_Na / g_K"`` or ``"tau_m < 2 * tau_h"``. Those
strings are saved by :meth:`ParameterBank.to_dict` and restored by
:meth:`ParameterBank.from_dict`.

Expressions are **not** run with ``eval``. They are parsed with :mod:`ast`
and evaluated by a small interpreter that allows only:

* numbers, ``True``/``False`` and parameter names,
* ``+ - * / // % **``, unary ``-``/``+``/``not``,
* comparisons (``< <= > >= == !=``, chained too), ``and``/``or``,
* ``x if cond else y``,
* calls to the functions in :data:`FUNCTIONS` (``log``, ``exp``, ``sqrt``,
  ``abs``, ``min``, ``max``, ...).

Attribute access, subscripts, lambdas, comprehensions and any other call are
rejected when the expression is created, so loading a config file cannot run
arbitrary code. Names refer to parameters; values may be scalars or NumPy
arrays, so the same expression works on one parameter set or a whole batch.
"""

from __future__ import annotations

import ast
import functools
import operator
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np


def _reduce_last(fn: Callable[..., Any]) -> Callable[[Any], Any]:
    """Reduce over the last axis, so a batch of vectors gives one value per row."""

    def reduce(x: Any) -> Any:
        arr = np.asarray(x)
        return fn(arr, axis=-1) if arr.ndim else arr

    return reduce


def _variadic(fn: Callable[[Any, Any], Any]) -> Callable[..., Any]:
    def apply(*args: Any) -> Any:
        if not args:
            raise ValueError("min()/max() need at least one argument.")
        return functools.reduce(fn, args)

    return apply


FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": np.abs,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "log2": np.log2,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "tanh": np.tanh,
    "arctan": np.arctan,
    "floor": np.floor,
    "ceil": np.ceil,
    "round": np.round,
    "min": _variadic(np.minimum),
    "max": _variadic(np.maximum),
    "where": np.where,
    "sum": _reduce_last(np.sum),
    "mean": _reduce_last(np.mean),
    "norm": _reduce_last(np.linalg.norm),
}
CONSTANTS: dict[str, float] = {"pi": float(np.pi), "e": float(np.e)}

_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_CMPOPS: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def _numeric(x: Any) -> Any:
    """Treat bool arrays as 0/1 integers in arithmetic, as Python does for bools."""
    if isinstance(x, np.ndarray) and x.dtype == bool:
        return x.astype(np.int64)
    return x


class Expression:
    """A parsed, safe arithmetic expression over parameter names.

    Args:
        source: The expression text, for example ``"a * b + 1"``.

    Raises:
        ValueError: If the text is not valid or uses anything outside the
            allowed subset.

    Example:
        >>> Expression("a * b")({"a": 2.0, "b": 3.0})
        6.0
    """

    def __init__(self, source: str) -> None:
        if not isinstance(source, str) or not source.strip():
            raise ValueError("An expression must be a non-empty string.")
        self.source = source.strip()
        try:
            tree = ast.parse(self.source, mode="eval")
            self._tree = tree.body
            self.names = sorted(self._check(self._tree))
        except SyntaxError as e:
            raise ValueError(f"Invalid expression {source!r}: {e.msg}") from e
        except (RecursionError, MemoryError) as e:
            raise ValueError("Expression is too deeply nested.") from e

    def __repr__(self) -> str:
        return f"Expression({self.source!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Expression) and other.source == self.source

    def __hash__(self) -> int:
        return hash(self.source)

    def __call__(self, values: Mapping[str, Any]) -> Any:
        return self._eval(self._tree, values)

    def _check(self, node: ast.AST) -> set[str]:
        """Validate ``node`` and return the parameter names it uses."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (bool, int, float)):
                return set()
            raise ValueError(
                f"Only numbers are allowed as constants in {self.source!r}."
            )
        if isinstance(node, ast.Name):
            if node.id in FUNCTIONS:
                raise ValueError(f"{node.id!r} is a function; call it with ().")
            return set() if node.id in CONSTANTS else {node.id}
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return self._check(node.left) | self._check(node.right)
        if isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.USub, ast.UAdd, ast.Not)
        ):
            return self._check(node.operand)
        names: set[str]
        if isinstance(node, ast.Compare) and all(
            type(op) in _CMPOPS for op in node.ops
        ):
            names = self._check(node.left)
            for comp in node.comparators:
                names |= self._check(comp)
            return names
        if isinstance(node, ast.BoolOp):
            names = set()
            for value in node.values:
                names |= self._check(value)
            return names
        if isinstance(node, ast.IfExp):
            return (
                self._check(node.test)
                | self._check(node.body)
                | self._check(node.orelse)
            )
        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in FUNCTIONS
                or node.keywords
            ):
                raise ValueError(
                    f"Only these functions may be called in an expression: "
                    f"{sorted(FUNCTIONS)} (in {self.source!r})."
                )
            names = set()
            for arg in node.args:
                names |= self._check(arg)
            return names
        raise ValueError(
            f"{type(node).__name__} is not allowed in expression {self.source!r}."
        )

    def _eval(self, node: ast.AST, values: Mapping[str, Any]) -> Any:
        if isinstance(node, ast.Constant):
            # Integers become floats so ``**`` cannot build huge integers.
            if isinstance(node.value, int) and not isinstance(node.value, bool):
                return float(node.value)
            return node.value
        if isinstance(node, ast.Name):
            # Parameter names win over the constants pi and e.
            if node.id in values:
                return values[node.id]
            if node.id in CONSTANTS:
                return CONSTANTS[node.id]
            return values[node.id]
        if isinstance(node, ast.BinOp):
            return _BINOPS[type(node.op)](
                _numeric(self._eval(node.left, values)),
                _numeric(self._eval(node.right, values)),
            )
        if isinstance(node, ast.UnaryOp):
            operand = self._eval(node.operand, values)
            if isinstance(node.op, ast.USub):
                return -_numeric(operand)
            if isinstance(node.op, ast.UAdd):
                return +_numeric(operand)
            return np.logical_not(operand)
        if isinstance(node, ast.Compare):
            left = self._eval(node.left, values)
            result: Any = True
            for op, comp in zip(node.ops, node.comparators, strict=True):
                right = self._eval(comp, values)
                result = np.logical_and(result, _CMPOPS[type(op)](left, right))
                left = right
            return result
        if isinstance(node, ast.BoolOp):
            combine = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            result = self._eval(node.values[0], values)
            for value in node.values[1:]:
                result = combine(result, self._eval(value, values))
            return result
        if isinstance(node, ast.IfExp):
            return np.where(
                self._eval(node.test, values),
                self._eval(node.body, values),
                self._eval(node.orelse, values),
            )
        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            args = [self._eval(a, values) for a in node.args]
            return FUNCTIONS[node.func.id](*args)
        raise AssertionError(
            "unreachable: expression was validated"
        )  # pragma: no cover
