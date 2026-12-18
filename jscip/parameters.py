"""Parameter classes for jscip.

* :class:`IndependentScalarParameter`: one int, float or bool value, either
  fixed or sampled from a prior (uniform over ``range`` by default, or any
  ``distribution=``), on a linear or log10 ``scale``.
* :class:`IndependentVectorParameter`: a 1D array value, fixed or sampled
  (element-wise uniform or multivariate normal).
* :class:`DerivedScalarParameter` / :class:`DerivedVectorParameter`: values
  computed from other parameters by a callable or a safe expression string.

``IndependentParameter(value, ...)`` and ``DerivedParameter(function, ...)``
are shorthands that build the scalar or vector class from their arguments.
"""

from __future__ import annotations

import logging
import numbers
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy import stats

from ._rng import SeedLike, resolve_rng
from .distributions import (
    ScalarPrior,
    check_kind_matches_type,
    config_from_frozen,
    frozen_from_config,
    is_log_uniform,
)
from .expressions import Expression

if TYPE_CHECKING:
    from .parameter_set import ParameterSet

logger = logging.getLogger(__name__)

ParamType = Literal["int", "float", "bool"]
Scale = Literal["linear", "log"]
_PARAM_TYPES = ("int", "float", "bool")


def _check_param_type(param_type: Any) -> None:
    if param_type is not None and param_type not in _PARAM_TYPES:
        raise ValueError("param_type must be 'int', 'float', 'bool', or None")


def _check_scale(scale: Any) -> None:
    if scale not in ("linear", "log"):
        raise ValueError("scale must be 'linear' or 'log'.")


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating, np.bool_))


def cast_array(values: Any, param_type: ParamType | None) -> np.ndarray:
    """Cast an array of draws to the dtype of ``param_type``."""
    arr = np.asarray(values)
    if param_type == "int":
        if arr.dtype.kind == "f":
            arr = np.round(arr)
        return arr.astype(np.int64)
    if param_type == "bool":
        if arr.dtype.kind == "f":
            # A float in [0, 1] (an optimizer's coordinate) rounds at 0.5,
            # matching from_unit, rather than "any nonzero is True".
            return arr >= 0.5
        return arr.astype(bool)
    if param_type == "float":
        return arr.astype(float)
    return arr


def _check_whole(value: Any, param_type: Any) -> None:
    """Refuse to silently truncate a fractional number into an int parameter.

    Covers Python and NumPy floats, 0-d arrays and ``Decimal``; ints, bools
    and strings (parsed later) pass through.
    """
    if param_type != "int":
        return
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    if isinstance(value, (str, bytes, bool, int, np.integer, np.bool_)):
        return
    try:
        whole = value == int(value)
    except (TypeError, ValueError, OverflowError):
        whole = not isinstance(value, numbers.Number)
    if not whole:
        raise ValueError(
            f"Cannot assign {value} to an int parameter: it is not a whole number. "
            "Declare the parameter with a float value (e.g. 100.0) to store fractions."
        )


class IndependentParameter:
    """Base class for independent parameters (scalar or vector).

    Calling ``IndependentParameter(value, ...)`` directly is a shorthand: it
    returns an :class:`IndependentVectorParameter` when ``value`` is a list,
    tuple or 1D array, and an :class:`IndependentScalarParameter` otherwise.
    Both are instances of ``IndependentParameter``.

    Attributes:
        is_sampled: Whether this parameter will be sampled from a distribution.
        param_type: Value type: ``'int'``, ``'float'`` or ``'bool'``.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        if cls is IndependentParameter:
            value = args[0] if args else kwargs.get("value")
            target: type = (
                IndependentVectorParameter
                if isinstance(value, (list, tuple, np.ndarray)) and np.ndim(value) == 1
                else IndependentScalarParameter
            )
            return object.__new__(target)
        return object.__new__(cls)

    def __init__(
        self,
        is_sampled: bool = False,
        param_type: ParamType | None = None,
    ):
        self._is_sampled = bool(is_sampled)
        _check_param_type(param_type)
        self._param_type = param_type

    @property
    def is_sampled(self) -> bool:
        """Whether this parameter is sampled (read-only)."""
        return self._is_sampled

    @property
    def param_type(self) -> ParamType | None:
        """The value type of this parameter."""
        return self._param_type

    @param_type.setter
    def param_type(self, param_type: ParamType | None) -> None:
        _check_param_type(param_type)
        old = self._param_type
        self._param_type = param_type
        try:
            self._retype()
        except ValueError:
            self._param_type = old
            raise

    def _retype(self) -> None:
        """Re-validate after ``param_type`` changes (subclasses rebuild)."""

    def _detect_type_from_value(self, value: Any) -> ParamType:
        """Detect ``'int'``, ``'float'`` or ``'bool'`` from a value."""
        if isinstance(value, (bool, np.bool_)):
            return "bool"
        if isinstance(value, (int, np.integer)):
            return "int"
        if isinstance(value, (float, np.floating)):
            return "float"
        if isinstance(value, np.ndarray):
            if value.size == 0:
                raise ValueError("Cannot detect type from empty array")
            return self._detect_type_from_value(value.flat[0])
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                raise ValueError("Cannot detect type from empty sequence")
            return self._detect_type_from_value(value[0])
        try:
            int(value)
            return "int"
        except (ValueError, TypeError):
            try:
                float(value)
                return "float"
            except (ValueError, TypeError):
                raise ValueError(f"Cannot detect type from value: {value}") from None

    def _apply_type_constraint(self, value: Any) -> Any:
        """Convert a single value to this parameter's type."""
        target_type = self._param_type or self._detect_type_from_value(value)
        if target_type == "int":
            return int(value)
        if target_type == "float":
            return float(value)
        return bool(value)

    def sample(
        self, size: int | None = None, rng: SeedLike = None, *, seed: SeedLike = None
    ) -> Any:
        """Draw values. Implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement sample()")

    def copy(self) -> IndependentParameter:
        """Return a copy. Implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement copy()")


class DerivedParameter:
    """Base class for derived parameters (scalar or vector).

    Derived parameters are computed from other parameters. They are never
    sampled. ``DerivedParameter(function)`` is a shorthand for
    :class:`DerivedScalarParameter`; pass ``output_shape=`` to get a
    :class:`DerivedVectorParameter`.

    Attributes:
        function: Callable taking a ``ParameterSet`` (or, when
            ``vectorized``, a ``DataFrame`` of a whole batch).
        expression: The expression string if the parameter was defined by
            one, else ``None``. Only expression-defined parameters can be
            serialized.
        vectorized: Whether ``function`` works on a whole batch at once.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        if cls is DerivedParameter:
            target = (
                DerivedVectorParameter
                if "output_shape" in kwargs
                or (len(args) >= 2 and isinstance(args[1], tuple))
                else DerivedScalarParameter
            )
            return object.__new__(target)
        return object.__new__(cls)

    def __init__(
        self,
        function: Callable[[Any], Any] | str,
        vectorized: bool = False,
    ) -> None:
        if isinstance(function, (str, Expression)):
            try:
                expr = (
                    function
                    if isinstance(function, Expression)
                    else Expression(function)
                )
            except ValueError as e:
                raise ValueError(
                    f"Function must be callable or a valid expression string: {e}"
                ) from e
            self.expression: str | None = expr.source
            self.function: Callable[[Any], Any] = expr
            self.vectorized = True
        else:
            if not callable(function):
                raise ValueError("Function must be callable.")
            self.expression = None
            self.function = function
            self.vectorized = bool(vectorized)
        self._is_sampled = False

    @property
    def is_sampled(self) -> bool:
        """Always ``False`` for derived parameters."""
        return self._is_sampled

    @property
    def _label(self) -> str:
        if self.expression is not None:
            return repr(self.expression)
        return getattr(self.function, "__name__", repr(self.function))

    def compute(self, parameters: ParameterSet) -> Any:
        """Compute the value for one parameter set. Implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement compute()")

    def copy(self) -> DerivedParameter:
        """Return a copy. Implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement copy()")


class IndependentScalarParameter(IndependentParameter):
    """A scalar parameter, fixed or sampled from a prior.

    Args:
        value: Default value. Its type (int, float or bool) sets
            ``param_type`` unless ``param_type`` is given.
        is_sampled: Whether to sample this parameter.
        range: Optional inclusive bounds ``(low, high)``. Without a
            ``distribution`` a sampled parameter needs a range and is drawn
            uniformly over it (log-uniformly when ``scale="log"``, uniformly
            over the integers for int parameters). With a ``distribution``
            the distribution is truncated to the range.
        distribution: Optional prior: a config dict such as
            ``{"kind": "normal", "loc": 0, "scale": 1}`` or a frozen
            ``scipy.stats`` distribution. See :mod:`jscip.distributions` for
            the supported kinds. Bool parameters default to a fair coin.
        scale: ``"linear"`` or ``"log"``. The default is ``"log"`` for a
            sampled parameter with a log-uniform ``distribution`` (asking for
            ``"linear"`` there is an error) and ``"linear"`` otherwise. A
            log-scale parameter must be positive. Its default prior is
            log-uniform, its grid points are log-spaced and
            :meth:`ParameterBank.to_unit` maps it through ``log10``.
        grid_points: Number of grid points, an explicit list of points, or
            ``None``. Used by :meth:`ParameterBank.compute_hypergrid` and
            ``design(method="grid")``.
        grid_scale: Grid spacing, ``"linear"`` or ``"log"``. Defaults to
            ``scale``.
        param_type: Optional explicit type, ``'int'``, ``'float'`` or
            ``'bool'``.

    Raises:
        ValueError: If types are invalid, the range is malformed, the value
            lies outside the range, or the distribution does not fit the
            parameter type.
    """

    def __init__(
        self,
        value: Any,
        is_sampled: bool = False,
        range: Sequence[float] | None = None,
        distribution: dict[str, Any] | Any | None = None,
        scale: Scale | None = None,
        grid_points: int | Sequence[float] | None = None,
        grid_scale: Scale | None = None,
        param_type: ParamType | None = None,
    ):
        super().__init__(is_sampled=is_sampled, param_type=param_type)
        if self._param_type is None:
            self._param_type = self._detect_type_from_value(value)
        value = self._apply_type_constraint(value)
        range_ = self._normalize_range(range)
        self._validate_value_and_range(value, range_)
        self._value = value
        self._range = range_
        self._distribution = distribution
        self._log_uniform = (
            is_sampled and self._param_type == "float" and is_log_uniform(distribution)
        )
        if scale is None:
            scale = "log" if self._log_uniform else "linear"
        _check_scale(scale)
        if self._log_uniform and scale == "linear":
            raise ValueError(
                "A log-uniform distribution needs scale='log'; leave out scale, "
                "or use another distribution for a linear scale."
            )
        self._scale: Scale = scale
        self._check_scale_fits()
        self._grid_scale: Scale | None = grid_scale
        self._prior = self._build_prior()
        if scale == "log" and self._prior is not None and self._prior.support[0] < 0:
            raise ValueError(
                "scale='log' needs a positive prior; give a positive range or "
                "a distribution with positive support."
            )
        self._validate_grid_config(grid_points, self.grid_scale)
        self._grid_points = grid_points

    # ----------------------------------------------------------- properties

    @property
    def value(self) -> Any:
        """Default (fixed) value of the parameter."""
        return self._value

    @value.setter
    def value(self, value: Any) -> None:
        _check_whole(value, self._param_type)
        value = self._apply_type_constraint(value)
        self._validate_value_and_range(value, self._range)
        if self._scale == "log" and value <= 0:
            raise ValueError("scale='log' needs a positive value.")
        self._value = value

    @property
    def range(self) -> tuple[float, float] | None:
        """Inclusive bounds ``(low, high)`` or ``None``."""
        return self._range

    @range.setter
    def range(self, range: Sequence[float] | None) -> None:
        range_ = self._normalize_range(range)
        self._validate_value_and_range(self._value, range_)
        old = self._range
        self._range = range_
        try:
            self._check_scale_fits()
            self._prior = self._build_prior()
        except ValueError:
            self._range = old
            raise

    @property
    def distribution(self) -> dict[str, Any] | Any | None:
        """The ``distribution`` argument (config dict, frozen dist or None)."""
        return self._distribution

    @property
    def scale(self) -> Scale:
        """``"linear"`` or ``"log"``."""
        return self._scale

    @property
    def prior(self) -> ScalarPrior | None:
        """The prior used for sampling, or ``None`` if not sampled."""
        return self._prior

    @property
    def grid_points(self) -> int | Sequence[float] | None:
        """Grid configuration for hypergrids."""
        return self._grid_points

    @grid_points.setter
    def grid_points(self, grid_points: int | Sequence[float] | None) -> None:
        self._validate_grid_config(grid_points, self.grid_scale)
        self._grid_points = grid_points

    @property
    def grid_scale(self) -> Scale:
        """Grid spacing; defaults to ``scale``."""
        return self._grid_scale or self._scale

    @grid_scale.setter
    def grid_scale(self, grid_scale: Scale) -> None:
        self._validate_grid_config(self._grid_points, grid_scale)
        self._grid_scale = grid_scale

    @property
    def bounds(self) -> tuple[float, float]:
        """Lowest and highest value this parameter can take.

        For a sampled parameter this is the prior's support (its range, or
        the distribution's support, which may be infinite). For a fixed
        parameter it is the range, or ``(value, value)``.
        """
        if self._prior is not None:
            return self._prior.support
        if self._range is not None:
            return self._range
        return (float(self._value), float(self._value))

    def __repr__(self) -> str:
        extra = ""
        if self._distribution is not None:
            extra += f", distribution={self._distribution}"
        if self._scale != "linear":
            extra += f", scale={self._scale!r}"
        return (
            f"IndependentScalarParameter(value={self.value}, range={self.range}, "
            f"is_sampled={self.is_sampled}{extra})"
        )

    __str__ = __repr__

    # ----------------------------------------------------------- validation

    @staticmethod
    def _normalize_range(range: Any) -> tuple[float, float] | None:
        if range is None:
            return None
        if not isinstance(range, (tuple, list)) or len(range) != 2:
            raise ValueError("Range must be a tuple of two elements.")
        if not all(_is_number(x) for x in range):
            raise ValueError("Range must contain only numeric values.")
        low, high = range
        if low > high:
            raise ValueError(f"Range low must be <= high, got {tuple(range)}.")
        return (low, high)

    def _validate_value_and_range(
        self, value: Any, range: tuple[float, float] | None
    ) -> None:
        if not _is_number(value):
            raise ValueError("Value must be a number.")
        if range is not None and not (range[0] <= value <= range[1]):
            raise ValueError(f"Value {value} is not within the range {range}.")

    def _retype(self) -> None:
        old_value = self._value
        _check_whole(self._value, self._param_type)
        self._value = self._apply_type_constraint(self._value)
        try:
            self._check_scale_fits()
            self._prior = self._build_prior()
        except ValueError:
            self._value = old_value
            raise

    def _check_scale_fits(self) -> None:
        if self._scale != "log":
            return
        if self._param_type != "float":
            raise ValueError("scale='log' needs a float parameter.")
        if self._value <= 0 or not self._range_allows_log():
            raise ValueError("scale='log' needs a positive value and range.")

    def _range_allows_log(self) -> bool:
        """Whether the bounds are positive, as far as the range decides them.

        A log-uniform prior has positive bounds even if the range reaches 0.
        """
        return self._range is None or self._range[0] > 0 or self._log_uniform

    def _validate_grid_config(
        self,
        grid_points: int | Sequence[float] | None,
        grid_scale: Any,
    ) -> None:
        if grid_points is not None:
            if isinstance(grid_points, bool) or not isinstance(
                grid_points, (int, Sequence)
            ):
                raise ValueError("grid_points must be int, Sequence[float], or None.")
            if isinstance(grid_points, int):
                if grid_points <= 0:
                    raise ValueError(
                        "grid_points must be positive when specified as int."
                    )
            else:
                if len(grid_points) == 0:
                    raise ValueError("grid_points sequence cannot be empty.")
                if not all(_is_number(x) for x in grid_points):
                    raise ValueError(
                        "grid_points sequence must contain only numeric values."
                    )

        if grid_scale not in ("linear", "log"):
            raise ValueError("grid_scale must be 'linear' or 'log'.")
        if grid_scale == "log" and grid_points is not None:
            if isinstance(grid_points, int):
                if not self._range_allows_log():
                    raise ValueError(
                        "Range must be positive for logarithmic grid scaling."
                    )
            else:
                if any(x <= 0 for x in grid_points):
                    raise ValueError(
                        "Grid points must be positive for logarithmic scaling."
                    )
        if (
            grid_points is not None
            and not isinstance(grid_points, int)
            and self._range is not None
        ):
            outside = [
                x for x in grid_points if not self._range[0] <= x <= self._range[1]
            ]
            if outside:
                raise ValueError(
                    f"grid_points {outside} lie outside the range {self._range}."
                )
        if (
            isinstance(grid_points, int)
            and self._range is None
            and self._is_sampled
            and self._distribution is None
            and self._param_type != "bool"
        ):
            raise ValueError("grid_points as int needs a range.")

    def _build_prior(self) -> ScalarPrior | None:
        if not self._is_sampled:
            return None
        dist = self._distribution
        ptype = self._param_type
        assert ptype is not None
        if dist is None:
            if ptype == "bool":
                return ScalarPrior(stats.bernoulli(0.5), self._range)
            if self._range is None:
                raise ValueError(
                    "If is_sampled is True, range must be a tuple of two "
                    "numeric values (or give a distribution)."
                )
            if ptype == "int":
                dist = {"kind": "randint"}
            elif self._scale == "log":
                dist = {"kind": "loguniform"}
            else:
                dist = {"kind": "uniform"}
            return ScalarPrior(frozen_from_config(dist, self._range), self._range)
        if isinstance(dist, dict):
            kind = dist.get("kind")
            if kind != "scipy":
                check_kind_matches_type(str(kind), ptype)
            frozen = frozen_from_config(dist, self._range)
        elif hasattr(dist, "rvs") and hasattr(dist, "ppf"):
            frozen = dist
        else:
            raise ValueError(
                "distribution must be a config dict or a frozen scipy.stats "
                "distribution."
            )
        discrete = isinstance(getattr(frozen, "dist", None), stats.rv_discrete)
        if ptype == "float" and discrete:
            raise ValueError("A discrete distribution needs an int or bool parameter.")
        if ptype in ("int", "bool") and not discrete:
            raise ValueError(
                f"A continuous distribution cannot produce {ptype} values."
            )
        return ScalarPrior(frozen, self._range)

    # ----------------------------------------------------------- behaviour

    def sample(
        self,
        size: int | None = None,
        rng: SeedLike = None,
        *,
        seed: SeedLike = None,
    ) -> Any:
        """Draw values from the prior, or return the fixed value.

        Args:
            size: Number of draws. ``None`` returns one value.
            rng: NumPy random generator (advanced by the call).
            seed: Seed for reproducible draws. Give ``rng`` or ``seed``, not
                both; with neither, a fresh generator is used.

        Returns:
            One value of the parameter's type if ``size`` is ``None``,
            otherwise an array of length ``size``.
        """
        n = 1 if size is None else int(size)
        if self._prior is None:
            draws = np.full(n, self._value)
        else:
            draws = self._prior.sample(n, resolve_rng(seed, rng))
        draws = cast_array(draws, self._param_type)
        if size is None:
            return draws[0].item()
        return draws

    def log_prob(self, x: Any) -> np.ndarray:
        """Log prior density (or mass) at ``x``; ``-inf`` outside the support.

        A fixed parameter has no prior and always returns 0.
        """
        x = np.asarray(x, dtype=float)
        if self._prior is None:
            return np.zeros_like(x, dtype=float)
        return self._prior.log_prob(x)

    @property
    def prior_vanishes_at_edges(self) -> bool:
        """Whether the prior is a continuous non-flat distribution.

        Its density may be 0 at the support's edges, so ``ppf(0)`` or
        ``ppf(1)`` can give a value with ``log_prob = -inf``.
        """
        prior = self._prior
        return (
            prior is not None
            and not prior.discrete
            and not (prior._flat or prior._log_flat)
        )

    def ppf(self, u: Any) -> np.ndarray:
        """Map ``u`` in [0, 1] through the prior's inverse CDF."""
        if self._prior is None:
            return np.full(np.shape(u), float(self._value))
        return self._prior.ppf(u)

    def to_config(self) -> dict[str, Any]:
        """Describe this parameter as a JSON-compatible dict."""
        dist = self._distribution
        if dist is not None and not isinstance(dist, dict):
            dist = config_from_frozen(dist)
        return {
            "type": "scalar",
            "value": self._value,
            "is_sampled": self._is_sampled,
            "range": None if self._range is None else list(self._range),
            "distribution": dist,
            "scale": self._scale,
            "grid_points": (
                list(self._grid_points)
                if isinstance(self._grid_points, Sequence)
                else self._grid_points
            ),
            "grid_scale": self._grid_scale,
            "param_type": self._param_type,
        }

    def copy(self) -> IndependentScalarParameter:
        """Return a copy with the same configuration."""
        return self._replace()

    def _replace(self, **changes: Any) -> IndependentScalarParameter:
        """A copy with some constructor arguments changed."""
        kwargs: dict[str, Any] = {
            "value": self._value,
            "is_sampled": self._is_sampled,
            "range": self._range,
            "distribution": self._distribution,
            "scale": self._scale,
            "grid_points": self._grid_points,
            "grid_scale": self._grid_scale,
            "param_type": self._param_type,
        }
        kwargs.update(changes)
        return IndependentScalarParameter(**kwargs)


class DerivedScalarParameter(DerivedParameter):
    """A scalar computed from other parameters.

    Args:
        function: A callable ``f(ps: ParameterSet) -> value``, or a safe
            expression string such as ``"a * b"`` (see
            :mod:`jscip.expressions`). A derived parameter may use other
            derived parameters in any declaration order.
        param_type: Optional type to cast the result to.
        vectorized: Set to ``True`` if ``function`` accepts a whole batch as
            a ``DataFrame`` and returns one value per row. Expressions are
            always vectorized.
    """

    def __init__(
        self,
        function: Callable[[Any], Any] | str,
        param_type: ParamType | None = None,
        vectorized: bool = False,
    ) -> None:
        super().__init__(function, vectorized=vectorized)
        _check_param_type(param_type)
        self._param_type = param_type

    @property
    def param_type(self) -> ParamType | None:
        """Type the result is cast to, if any."""
        return self._param_type

    def __repr__(self) -> str:
        return f"DerivedScalarParameter(function={self._label})"

    def compute(self, parameters: ParameterSet) -> Any:
        """Compute the value for one parameter set."""
        from .parameter_set import ParameterSet

        if not isinstance(parameters, ParameterSet):
            raise ValueError("Parameters must be an instance of ParameterSet.")
        result = self.function(parameters)
        if isinstance(result, np.ndarray) and result.ndim == 0:
            result = result.item()
        if isinstance(result, np.generic):
            result = result.item()
        if self._param_type == "int":
            result = int(result)
        elif self._param_type == "float":
            result = float(result)
        elif self._param_type == "bool":
            result = bool(result)
        return result

    def to_config(self) -> dict[str, Any]:
        """Describe this parameter as a JSON-compatible dict."""
        if self.expression is None:
            raise ValueError(
                "A derived parameter defined by a Python callable cannot be "
                "serialized; define it with an expression string instead."
            )
        return {
            "type": "derived",
            "expression": self.expression,
            "param_type": self._param_type,
        }

    def copy(self) -> DerivedScalarParameter:
        """Return a copy wrapping the same function."""
        return DerivedScalarParameter(
            self.expression if self.expression is not None else self.function,
            param_type=self._param_type,
            vectorized=self.vectorized,
        )


class DerivedVectorParameter(DerivedParameter):
    """A 1D array computed from other parameters.

    Args:
        function: Callable ``f(ps: ParameterSet) -> numpy.ndarray``.
        output_shape: Expected shape of the result, e.g. ``(3,)``.
    """

    def __init__(
        self,
        function: Callable[[ParameterSet], np.ndarray],
        output_shape: tuple[int, ...],
    ) -> None:
        if isinstance(function, str):
            raise ValueError(
                "Function must be callable (DerivedVectorParameter does not "
                "take expression strings)."
            )
        super().__init__(function)
        if not isinstance(output_shape, tuple):
            raise ValueError("output_shape must be a tuple")
        if not all(isinstance(d, int) and d > 0 for d in output_shape):
            raise ValueError("output_shape must contain positive integers")
        self._output_shape = output_shape

    @property
    def output_shape(self) -> tuple[int, ...]:
        """Expected output shape."""
        return self._output_shape

    @property
    def shape(self) -> tuple[int, ...]:
        """Alias for ``output_shape``."""
        return self._output_shape

    def __repr__(self) -> str:
        return (
            f"DerivedVectorParameter(function={self._label}, "
            f"output_shape={self.output_shape})"
        )

    def compute(self, parameters: ParameterSet) -> np.ndarray:
        """Compute the vector for one parameter set."""
        from .parameter_set import ParameterSet

        if not isinstance(parameters, ParameterSet):
            raise ValueError("Parameters must be an instance of ParameterSet.")
        result = self.function(parameters)
        if not isinstance(result, np.ndarray):
            raise ValueError(f"Function must return a numpy array, got {type(result)}")
        if result.shape != self._output_shape:
            raise ValueError(
                f"Function output shape {result.shape} does not match "
                f"expected shape {self._output_shape}"
            )
        return result

    def to_config(self) -> dict[str, Any]:
        """Always raises ``ValueError``: a Python callable cannot be saved."""
        raise ValueError(
            "DerivedVectorParameter wraps a Python callable and cannot be "
            "serialized; re-attach it after loading."
        )

    def copy(self) -> DerivedVectorParameter:
        """Return a copy wrapping the same function."""
        return DerivedVectorParameter(self.function, self._output_shape)


class IndependentVectorParameter(IndependentParameter):
    """A 1D array parameter, fixed or sampled.

    Args:
        value: Default value, a list or 1D array of length N.
        is_sampled: Whether to sample this parameter.
        range: ``(low, high)`` as two scalars (same for every element) or
            two length-N sequences. Required for ``"uniform"``.
        distribution: ``"uniform"`` (independent per element; log-uniform
            when ``scale="log"``) or ``"mvnormal"``.
        cov: Covariance matrix (N x N) for ``"mvnormal"``. Defaults to the
            identity.
        mean: Mean for ``"mvnormal"``. Defaults to the middle of ``range``,
            or to ``value`` without a range.
        scale: ``"linear"`` or ``"log"`` (``"uniform"`` only).
        param_type: Optional explicit element type.

    With ``"mvnormal"`` and a range, draws outside the range are rejected
    and redrawn (the distribution is truncated to the box), and
    ``log_prob`` is renormalized by the probability of the box.
    """

    def __init__(
        self,
        value: list[Any] | np.ndarray,
        is_sampled: bool = False,
        range: (
            tuple[list[float] | np.ndarray, list[float] | np.ndarray]
            | tuple[float, float]
            | None
        ) = None,
        distribution: Literal["uniform", "mvnormal"] = "uniform",
        cov: np.ndarray | None = None,
        mean: np.ndarray | list[float] | None = None,
        scale: Scale = "linear",
        param_type: ParamType | None = None,
    ):
        super().__init__(is_sampled=is_sampled, param_type=param_type)
        temp_value = self._validate_and_convert_value(value)
        self._shape: tuple[int] = (int(temp_value.shape[0]),)
        if param_type is None and temp_value.size > 0:
            first = value[0] if isinstance(value, (list, tuple)) else temp_value.flat[0]
            self._param_type = self._detect_type_from_value(first)
        if temp_value.size > 0:
            temp_value = np.array([self._apply_type_constraint(x) for x in temp_value])
        self._value = self._validate_and_convert_value(temp_value)
        self._range = self._validate_and_convert_range(range, self._shape[0])
        if distribution not in ("uniform", "mvnormal"):
            raise ValueError(
                "distribution must be 'uniform' or 'mvnormal' (for a log-uniform "
                "vector use 'uniform' with scale='log')"
            )
        self._distribution: Literal["uniform", "mvnormal"] = distribution
        _check_scale(scale)
        self._scale: Scale = scale
        if is_sampled and self._shape[0] == 0:
            raise ValueError(
                "Cannot sample from a zero-length IndependentVectorParameter."
            )
        if is_sampled and range is None and distribution == "uniform":
            raise ValueError("If is_sampled is True, range must be provided.")
        if (
            is_sampled
            and distribution == "uniform"
            and self._range is not None
            and self._param_type == "float"
            and not np.all(self._range[0] < self._range[1])
        ):
            raise ValueError(
                "A sampled vector needs low < high in every element; use "
                "is_sampled=False for a fixed value."
            )
        if (
            is_sampled
            and distribution == "uniform"
            and self._range is not None
            and not (
                np.all(np.isfinite(self._range[0]))
                and np.all(np.isfinite(self._range[1]))
            )
        ):
            raise ValueError(
                f"A sampled 'uniform' vector needs a finite range, got {range}."
            )
        if scale == "log":
            if distribution != "uniform" or self._param_type != "float":
                raise ValueError("scale='log' needs a float 'uniform' vector.")
            if np.any(self._value <= 0) or (
                self._range is not None and np.any(self._range[0] <= 0)
            ):
                raise ValueError("scale='log' needs a positive value and range.")

        n = self._shape[0]
        self._cov: np.ndarray | None = None
        self._mean: np.ndarray | None = None
        self._dist: Any = None
        self._log_mass = 0.0
        if distribution == "mvnormal":
            if self._param_type != "float":
                raise ValueError("'mvnormal' needs a float vector.")
            cov_matrix = np.eye(n) if cov is None else np.asarray(cov, dtype=float)
            if cov_matrix.shape != (n, n):
                raise ValueError(
                    f"Covariance matrix must be {n}x{n}, got {cov_matrix.shape}"
                )
            if mean is not None:
                mean_arr = np.asarray(mean, dtype=float)
                if mean_arr.shape != (n,):
                    raise ValueError(f"mean must have shape ({n},)")
            elif self._range is not None:
                mean_arr = (self._range[0] + self._range[1]) / 2.0
            else:
                mean_arr = self._value.astype(float)
            self._cov = cov_matrix
            self._mean = mean_arr
            if is_sampled:
                self._dist = stats.multivariate_normal(mean=mean_arr, cov=cov_matrix)
                if self._range is not None:
                    mass = float(
                        self._dist.cdf(
                            self._range[1],
                            lower_limit=self._range[0],
                            rng=np.random.default_rng(0),
                        )
                    )
                    if not mass > 0:
                        raise ValueError("The mvnormal has no mass inside range.")
                    self._log_mass = float(np.log(min(mass, 1.0)))

    def _validate_and_convert_value(self, value: list[Any] | np.ndarray) -> np.ndarray:
        dtype = {"int": int, "float": float, "bool": bool}.get(self._param_type or "")
        arr = np.asarray(value, dtype=dtype) if dtype else np.asarray(value)
        if arr.ndim != 1:
            raise ValueError(
                "IndependentVectorParameter value must be 1D (Nx1), "
                f"got shape {arr.shape}"
            )
        return arr

    def _validate_and_convert_range(
        self, range: Any, n: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if range is None:
            return None
        if not isinstance(range, (tuple, list)) or len(range) != 2:
            raise ValueError("range must be a tuple of (low, high)")
        low, high = range
        if _is_number(low) and _is_number(high):
            low_arr = np.full(n, float(low))
            high_arr = np.full(n, float(high))
        else:
            low_arr = np.asarray(low, dtype=float)
            high_arr = np.asarray(high, dtype=float)
            if low_arr.shape != (n,) or high_arr.shape != (n,):
                raise ValueError(
                    f"range arrays must have shape ({n},), "
                    f"got low: {low_arr.shape}, high: {high_arr.shape}"
                )
        if not np.all(low_arr <= high_arr):
            raise ValueError("All low values must be <= corresponding high values")
        if not np.all((self._value >= low_arr) & (self._value <= high_arr)):
            raise ValueError(
                f"Value {self._value} is not within range [{low_arr}, {high_arr}]"
            )
        return (low_arr, high_arr)

    def _retype(self) -> None:
        if self._scale == "log" and self._param_type != "float":
            raise ValueError("scale='log' needs a float 'uniform' vector.")
        for v in self._value.ravel():
            _check_whole(v, self._param_type)
        self._value = np.array([self._apply_type_constraint(x) for x in self._value])

    @property
    def value(self) -> np.ndarray:
        """Default (fixed) value."""
        return self._value

    @value.setter
    def value(self, value: list[Any] | np.ndarray) -> None:
        for v in np.ravel(np.asarray(value, dtype=object)):
            _check_whole(v, self._param_type)
        if self._param_type is not None:
            value = np.array([self._apply_type_constraint(x) for x in value])
        new_value = self._validate_and_convert_value(value)
        if new_value.shape != self._shape:
            raise ValueError(
                f"New value shape {new_value.shape} does not match parameter "
                f"shape {self._shape}"
            )
        if self._range is not None:
            low, high = self._range
            if not np.all((new_value >= low) & (new_value <= high)):
                raise ValueError(
                    f"Value {new_value} is not within range [{low}, {high}]"
                )
        self._value = new_value

    @property
    def shape(self) -> tuple[int]:
        """``(N,)``."""
        return self._shape

    @property
    def size(self) -> int:
        """Number of elements N."""
        return self._shape[0]

    @property
    def range(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Element-wise bounds ``(low, high)`` or ``None``."""
        return self._range

    @property
    def distribution(self) -> str:
        """``"uniform"`` or ``"mvnormal"``."""
        return self._distribution

    @property
    def scale(self) -> Scale:
        """``"linear"`` or ``"log"``."""
        return self._scale

    @property
    def cov(self) -> np.ndarray | None:
        """Covariance matrix for ``"mvnormal"``."""
        return self._cov

    @property
    def mean(self) -> np.ndarray | None:
        """Mean for ``"mvnormal"``."""
        return self._mean

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Element-wise lowest and highest values (may be infinite).

        For int vectors these are the integers just inside the range.
        """
        if self._range is not None:
            if self._param_type == "int":
                return np.ceil(self._range[0]), np.floor(self._range[1])
            return self._range
        if self._is_sampled:
            n = self._shape[0]
            return np.full(n, -np.inf), np.full(n, np.inf)
        v = self._value.astype(float)
        return v, v.copy()

    def __repr__(self) -> str:
        return (
            f"IndependentVectorParameter(shape={self.shape}, value={self.value}, "
            f"is_sampled={self.is_sampled}, distribution={self.distribution})"
        )

    __str__ = __repr__

    def sample(
        self,
        size: int | None = None,
        rng: SeedLike = None,
        *,
        seed: SeedLike = None,
    ) -> np.ndarray:
        """Draw vectors, or return the fixed value.

        Args:
            size: Number of draws. ``None`` returns one vector of shape
                ``(N,)``; otherwise the result has shape ``(size, N)``.
            rng: NumPy random generator (advanced by the call).
            seed: Seed for reproducible draws (instead of ``rng``).
        """
        n = 1 if size is None else int(size)
        if not self._is_sampled:
            out = np.tile(self._value, (n, 1))
        else:
            gen = resolve_rng(seed, rng)
            out = self._draw(n, gen)
            out = cast_array(out, self._param_type)
        return out[0].copy() if size is None else out

    def _draw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        k = self._shape[0]
        if self._distribution == "uniform":
            return self.ppf(rng.uniform(size=(n, k)))
        assert self._dist is not None
        if self._range is None:
            return np.asarray(self._dist.rvs(size=n, random_state=rng)).reshape(n, k)
        low, high = self._range
        out = np.empty((n, k))
        filled = 0
        drawn = 0
        budget = 1000 * n + 1000
        while filled < n:
            if drawn > budget:
                raise RuntimeError(
                    "mvnormal draws fall outside range too often "
                    f"(accepted {filled} of {drawn})."
                )
            batch = max(2 * (n - filled), 16)
            cand = np.asarray(self._dist.rvs(size=batch, random_state=rng)).reshape(
                batch, k
            )
            drawn += batch
            ok = cand[np.all((cand >= low) & (cand <= high), axis=1)]
            take = min(len(ok), n - filled)
            out[filled : filled + take] = ok[:take]
            filled += take
        return out

    def ppf(self, u: np.ndarray) -> np.ndarray:
        """Map ``u`` in [0, 1]^N element-wise to values (``"uniform"`` only)."""
        u = np.asarray(u, dtype=float)
        if not self._is_sampled:
            return np.broadcast_to(self._value.astype(float), u.shape).copy()
        if self._distribution != "uniform":
            raise ValueError(
                "ppf is only defined for 'uniform' vectors, not 'mvnormal'."
            )
        assert self._range is not None
        low, high = self._range
        if self._param_type == "int":
            low, high = np.ceil(low), np.floor(high)
            out = np.minimum(np.floor(low + u * (high - low + 1)), high)
        elif self._param_type == "bool":
            out = (u >= 0.5).astype(float)
        elif self._scale == "log":
            out = 10 ** (np.log10(low) + u * (np.log10(high) - np.log10(low)))
        else:
            out = low + u * (high - low)
        # Keep box edges inside the range despite rounding (10 ** log10(high)).
        return np.asarray(np.clip(out, low, high), dtype=float)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        """Log prior density of each row of ``x`` (shape ``(n, N)``).

        Returns an array of length n; ``-inf`` outside the range. A fixed
        parameter always returns 0.
        """
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if not self._is_sampled:
            return np.zeros(x.shape[0])
        inside = np.ones(x.shape[0], dtype=bool)
        if self._range is not None:
            low, high = self._range
            inside = np.all((x >= low) & (x <= high), axis=1)
        if self._distribution == "mvnormal":
            assert self._dist is not None
            lp = np.atleast_1d(self._dist.logpdf(x)) - self._log_mass
        else:
            assert self._range is not None
            low, high = self._range
            if self._param_type == "int":
                count = np.floor(high) - np.ceil(low) + 1
                lp = np.full(x.shape[0], -np.sum(np.log(count)))
                inside &= np.all(x == np.round(x), axis=1)
            elif self._param_type == "bool":
                lp = np.full(x.shape[0], -self._shape[0] * np.log(2.0))
                inside &= np.all((x == 0) | (x == 1), axis=1)
            elif self._scale == "log":
                with np.errstate(divide="ignore", invalid="ignore"):
                    lp = -np.sum(np.log(x) + np.log(np.log(high) - np.log(low)), axis=1)
            else:
                width = high - low
                lp = np.full(x.shape[0], -np.sum(np.log(width)))
        return np.where(inside, lp, -np.inf)

    def to_config(self) -> dict[str, Any]:
        """Describe this parameter as a JSON-compatible dict."""
        return {
            "type": "vector",
            "value": self._value.tolist(),
            "is_sampled": self._is_sampled,
            "range": (
                None
                if self._range is None
                else [self._range[0].tolist(), self._range[1].tolist()]
            ),
            "distribution": self._distribution,
            "cov": None if self._cov is None else self._cov.tolist(),
            "mean": None if self._mean is None else self._mean.tolist(),
            "scale": self._scale,
            "param_type": self._param_type,
        }

    def copy(self) -> IndependentVectorParameter:
        """Return a copy with the same configuration."""
        return self._replace()

    def _replace(self, **changes: Any) -> IndependentVectorParameter:
        """A copy with some constructor arguments changed."""
        kwargs: dict[str, Any] = {
            "value": self._value.copy(),
            "is_sampled": self._is_sampled,
            "range": (
                None
                if self._range is None
                else (self._range[0].copy(), self._range[1].copy())
            ),
            "distribution": self._distribution,
            "cov": None if self._cov is None else self._cov.copy(),
            "mean": None if self._mean is None else self._mean.copy(),
            "scale": self._scale,
            "param_type": self._param_type,
        }
        kwargs.update(changes)
        return IndependentVectorParameter(**kwargs)


def _setting_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if value is not None and not isinstance(value, (str, bool, int, float)):
        raise ValueError(
            f"A Setting holds a number, string, bool or None, got {value!r}."
        )
    return value


class Setting:
    """A fixed option of the model or simulator, such as ``dt`` or a solver.

    A setting is part of the bank and of every ``ParameterSet`` and
    ``DataFrame`` the bank produces, and it is saved with the bank. It is
    never sampled or optimized: it has no range or prior and does not count
    in :attr:`ParameterBank.dim`. Expressions may use numeric settings, for
    example ``"3 ** ((celsius - 6.3) / 10)"``.

    Put settings in the bank's ``parameters`` mapping (or add one with
    :meth:`ParameterBank.add_parameter`); the bank keeps them in
    :attr:`ParameterBank.settings`.

    Args:
        value: A number, string, bool or None.
        description: Optional free text.
        unit: Optional unit text, such as ``"ms"``.

    Example:
        >>> Setting(0.025, unit="ms", description="integration step")
        Setting(0.025, unit='ms', description='integration step')
    """

    def __init__(
        self,
        value: Any,
        description: str | None = None,
        unit: str | None = None,
    ) -> None:
        self.value = value
        self.description = description
        self.unit = unit

    @property
    def value(self) -> Any:
        """The setting's value."""
        return self._value

    @value.setter
    def value(self, value: Any) -> None:
        self._value = _setting_value(value)

    def __repr__(self) -> str:
        extra = ""
        if self.unit is not None:
            extra += f", unit={self.unit!r}"
        if self.description is not None:
            extra += f", description={self.description!r}"
        return f"Setting({self._value!r}{extra})"

    __str__ = __repr__

    def to_config(self) -> dict[str, Any]:
        """Describe this setting as a JSON-compatible dict."""
        out: dict[str, Any] = {"type": "setting", "value": self._value}
        if self.unit is not None:
            out["unit"] = self.unit
        if self.description is not None:
            out["description"] = self.description
        return out

    def copy(self) -> Setting:
        """Return a copy."""
        return Setting(self._value, description=self.description, unit=self.unit)
