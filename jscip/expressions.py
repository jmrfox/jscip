"""Safe arithmetic expressions for derived parameters and constraints.

Derived parameters and constraints are usually Python callables, which cannot
be saved to a file. As an alternative they can be written as a short
expression string such as ``"g_Na / g_K"`` or ``"tau_m < 2 * tau_h"``. Those
strings are saved by :meth:`ParameterBank.to_dict` and restored by
:meth:`ParameterBank.from_dict`.

Expressions are **not** run with ``eval``. They are parsed with :mod:`ast`
and evaluated by a small interpreter that allows only:

* numbers, ``True``/``False`` and parameter names, including dotted names
  of grouped parameters such as ``soma.gNa`` (looked up whole, never as
  attribute access),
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
from collections.abc import Callable, Collection, Mapping
from typing import Any, NamedTuple

import numpy as np


def _reduce_last(
    fn: Callable[..., Any], keepdims: bool = False
) -> Callable[[Any], Any]:
    """Reduce over the last axis, so a batch of vectors gives one value per row.

    For one parameter set a vector ``(k,)`` reduces to a number. In batch
    mode (``keepdims``) a batch of vectors ``(n, k)`` gives ``(n, 1)``,
    lining up with batch scalars, which are evaluated with shape ``(n, 1)``.
    """

    def reduce(x: Any) -> Any:
        arr = np.asarray(x)
        return fn(arr, axis=-1, keepdims=keepdims) if arr.ndim else arr

    return reduce


def _variadic(
    fn: Callable[[Any, Any], Any], reduce: Callable[..., Any], keepdims: bool = False
) -> Callable[..., Any]:
    """``max(a, b, ...)`` is element-wise; ``max(v)`` reduces a vector."""

    def apply(*args: Any) -> Any:
        if not args:
            raise ValueError("min()/max() need at least one argument.")
        if len(args) == 1:
            return _reduce_last(reduce, keepdims)(args[0])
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
    "round": lambda x, digits=0.0: np.round(x, int(digits)),
    "min": _variadic(np.minimum, np.min),
    "max": _variadic(np.maximum, np.max),
    "where": np.where,
    "sum": _reduce_last(np.sum),
    "mean": _reduce_last(np.mean),
    "norm": _reduce_last(np.linalg.norm),
}
# Batch mode: reductions keep the reduced axis (see evaluate_batch).
_BATCH_FUNCTIONS: dict[str, Callable[..., Any]] = {
    **FUNCTIONS,
    "min": _variadic(np.minimum, np.min, keepdims=True),
    "max": _variadic(np.maximum, np.max, keepdims=True),
    "sum": _reduce_last(np.sum, keepdims=True),
    "mean": _reduce_last(np.mean, keepdims=True),
    "norm": _reduce_last(np.linalg.norm, keepdims=True),
}

# Allowed number of positional arguments per function: (min, max or None).
ARITY: dict[str, tuple[int, int | None]] = dict.fromkeys(FUNCTIONS, (1, 1))
ARITY.update({"round": (1, 2), "min": (1, None), "max": (1, None), "where": (3, 3)})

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
_NEGATED: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.GtE,
    ast.LtE: ast.Gt,
    ast.Gt: ast.LtE,
    ast.GtE: ast.Lt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
}


def _dotted(node: ast.Attribute) -> str | None:
    """``soma.gNa`` as one name, or None unless it is a chain of plain names."""
    parts = [node.attr]
    base: ast.AST = node.value
    while isinstance(base, ast.Attribute):
        parts.append(base.attr)
        base = base.value
    if not isinstance(base, ast.Name):
        return None
    parts.append(base.id)
    return ".".join(reversed(parts))


def _numeric(x: Any) -> Any:
    """Treat bool arrays as 0/1 integers in arithmetic, as Python does for bools."""
    if isinstance(x, (np.ndarray, np.bool_)) and x.dtype == bool:
        return x.astype(np.int64)
    return x


class _Ctx(NamedTuple):
    scope: Collection[str] | None
    funcs: Mapping[str, Callable[..., Any]]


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

    def __call__(
        self, values: Mapping[str, Any], scope: Collection[str] | None = None
    ) -> Any:
        """Evaluate with ``values`` (one parameter set or a batch).

        ``scope`` lists every parameter name of the bank. A name in the scope
        but missing from ``values`` raises ``KeyError`` (it is not computed
        yet), even if it is also a constant such as ``e``.
        """
        return self._eval(self._tree, values, _Ctx(scope, FUNCTIONS))

    def evaluate_batch(
        self,
        columns: Mapping[str, np.ndarray],
        n: int,
        scope: Collection[str] | None = None,
    ) -> np.ndarray:
        """Evaluate over a batch and return one value per row, shape ``(n,)``.

        Scalar columns (shape ``(n,)``) are viewed as ``(n, 1)`` so that they
        broadcast row by row against vector columns ``(n, k)``.
        """
        view = {k: (v[:, None] if v.ndim == 1 else v) for k, v in columns.items()}
        out = self._eval(self._tree, view, _Ctx(scope, _BATCH_FUNCTIONS))
        return self._per_row(out, n)

    def violation_batch(
        self,
        columns: Mapping[str, np.ndarray],
        n: int,
        scope: Collection[str] | None = None,
    ) -> np.ndarray:
        """How far each row is from satisfying the expression, shape ``(n,)``.

        Comparisons give the difference of their sides (``a < b`` gives
        ``a - b``), ``and`` the largest amount and ``or`` the smallest; see
        :meth:`ParameterBank.constraint_violations` for the full rules. These
        are the raw amounts: at equality a strict comparison gives 0, and an
        undefined side gives NaN.
        """
        view = {k: (v[:, None] if v.ndim == 1 else v) for k, v in columns.items()}
        out = self._amount(self._tree, view, _Ctx(scope, _BATCH_FUNCTIONS), False)
        return self._per_row(out, n)

    def _per_row(self, value: Any, n: int) -> np.ndarray:
        out = np.asarray(value)
        if out.ndim == 0:
            return np.full(n, out.item())
        if out.shape == (n, 1):
            return out[:, 0]
        if out.shape == (1, 1):
            return np.full(n, out[0, 0])
        raise ValueError(
            f"Expression {self.source!r} gives shape {out.shape} for a batch of "
            f"{n}; it must give one value per parameter set (reduce vectors "
            "with sum, mean, norm, min or max)."
        )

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
            return {node.id}
        if isinstance(node, ast.Attribute) and _dotted(node) is not None:
            return {str(_dotted(node))}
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
            low, high = ARITY[node.func.id]
            count = len(node.args)
            if (
                count < low
                or (high is not None and count > high)
                or any(isinstance(a, ast.Starred) for a in node.args)
            ):
                expected = (
                    f"{low}"
                    if low == high
                    else f"{low} to {high}"
                    if high
                    else f"{low} or more"
                )
                raise ValueError(
                    f"{node.func.id}() takes {expected} argument(s), got {count} "
                    f"(in {self.source!r})."
                )
            if (
                node.func.id == "round"
                and count == 2
                and not (
                    isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, int)
                    and not isinstance(node.args[1].value, bool)
                )
            ):
                raise ValueError(
                    f"round()'s digits must be a literal whole number, such as "
                    f"round(x, 2) (in {self.source!r})."
                )
            names = set()
            for arg in node.args:
                names |= self._check(arg)
            return names
        raise ValueError(
            f"{type(node).__name__} is not allowed in expression {self.source!r}."
        )

    def _amount(
        self, node: ast.AST, values: Mapping[str, Any], ctx: _Ctx, negate: bool
    ) -> Any:
        """Violation amount of ``node`` (of ``not node`` when ``negate``)."""
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return self._amount(node.operand, values, ctx, not negate)
        if isinstance(node, ast.BoolOp):
            parts = [self._amount(v, values, ctx, negate) for v in node.values]
            all_must_hold = isinstance(node.op, ast.And) != negate
        elif isinstance(node, ast.Compare):
            parts = []
            left = _numeric(self._eval(node.left, values, ctx))
            for op, comp in zip(node.ops, node.comparators, strict=True):
                right = _numeric(self._eval(comp, values, ctx))
                kind = _NEGATED[type(op)] if negate else type(op)
                if kind in (ast.Lt, ast.LtE):
                    parts.append(left - right)
                elif kind in (ast.Gt, ast.GtE):
                    parts.append(right - left)
                elif kind is ast.Eq:
                    parts.append(np.abs(left - right))
                else:
                    parts.append(np.where(np.not_equal(left, right), 0.0, 1.0))
                left = right
            all_must_hold = not negate
        else:
            holds = np.asarray(self._eval(node, values, ctx)).astype(bool)
            return np.where(holds != negate, 0.0, 1.0)
        # fmin skips NaN: one alternative with a defined amount is enough.
        return functools.reduce(np.maximum if all_must_hold else np.fmin, parts)

    def _eval(self, node: ast.AST, values: Mapping[str, Any], ctx: _Ctx) -> Any:
        if isinstance(node, ast.Constant):
            # Integers become floats so ``**`` cannot build huge integers.
            if isinstance(node.value, int) and not isinstance(node.value, bool):
                return float(node.value)
            return node.value
        if isinstance(node, ast.Name):
            # Parameter names win over the constants pi and e.
            if node.id in values:
                return values[node.id]
            if node.id in CONSTANTS and (ctx.scope is None or node.id not in ctx.scope):
                return CONSTANTS[node.id]
            raise KeyError(node.id)
        if isinstance(node, ast.Attribute):
            # A grouped name such as soma.gNa: one lookup, no getattr.
            name = str(_dotted(node))
            if name in values:
                return values[name]
            raise KeyError(name)
        if isinstance(node, ast.BinOp):
            return _BINOPS[type(node.op)](
                _numeric(self._eval(node.left, values, ctx)),
                _numeric(self._eval(node.right, values, ctx)),
            )
        if isinstance(node, ast.UnaryOp):
            operand = self._eval(node.operand, values, ctx)
            if isinstance(node.op, ast.USub):
                return -_numeric(operand)
            if isinstance(node.op, ast.UAdd):
                return +_numeric(operand)
            return np.logical_not(operand)
        if isinstance(node, ast.Compare):
            left = self._eval(node.left, values, ctx)
            result: Any = True
            for op, comp in zip(node.ops, node.comparators, strict=True):
                right = self._eval(comp, values, ctx)
                result = np.logical_and(result, _CMPOPS[type(op)](left, right))
                left = right
            return result
        if isinstance(node, ast.BoolOp):
            combine = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            result = self._eval(node.values[0], values, ctx)
            for value in node.values[1:]:
                result = combine(result, self._eval(value, values, ctx))
            return result
        if isinstance(node, ast.IfExp):
            return np.where(
                self._eval(node.test, values, ctx),
                self._eval(node.body, values, ctx),
                self._eval(node.orelse, values, ctx),
            )
        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            args = [self._eval(a, values, ctx) for a in node.args]
            return ctx.funcs[node.func.id](*args)
        raise AssertionError(
            "unreachable: expression was validated"
        )  # pragma: no cover
