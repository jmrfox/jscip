"""ParameterBank: a collection of parameters with sampling and conversions.

Array convention
----------------
Everywhere a bank takes or returns a plain NumPy array, the array holds the
**sampled** parameters only, in the bank's canonical order, with vector
parameters flattened element by element. Its width is :attr:`ParameterBank.dim`
and :attr:`ParameterBank.dim_names` names each column (``"v[0]"`` for element
0 of vector ``v``). Fixed parameters take their ``value`` and derived
parameters are recomputed. ``array_mode`` only chooses whether ``sample`` and
``design`` *return* arrays or ``ParameterSet``/``DataFrame`` objects.
"""

from __future__ import annotations

import logging
import math
import operator
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from ._batch import Batch
from ._rng import SeedLike, resolve_rng
from .constraints import Constraint, ConstraintLike, as_constraint
from .expressions import Expression
from .parameter_set import ParameterSet
from .parameters import (
    DerivedScalarParameter,
    DerivedVectorParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
    Setting,
    cast_array,
)

logger = logging.getLogger(__name__)

Parameter = (
    IndependentScalarParameter
    | IndependentVectorParameter
    | DerivedScalarParameter
    | DerivedVectorParameter
)
Independent = IndependentScalarParameter | IndependentVectorParameter
Derived = DerivedScalarParameter | DerivedVectorParameter
_PARAM_CLASSES = (
    IndependentScalarParameter,
    IndependentVectorParameter,
    DerivedScalarParameter,
    DerivedVectorParameter,
)
#: Largest candidate batch drawn at once during rejection sampling.
MAX_BATCH_ROWS = 250_000


def _in_group(name: str, group: str) -> bool:
    """Whether ``name`` belongs to ``group`` (``soma.gNa`` is in ``soma``)."""
    return name.startswith(group + ".")


def _check_names(names: Sequence[str]) -> None:
    """Dotted names need non-empty parts; a name cannot also be a group."""
    for name in names:
        if not isinstance(name, str):
            raise ValueError(f"Parameter names must be strings, got {name!r}.")
        if "." in name and any(
            not part or part != part.strip() for part in name.split(".")
        ):
            raise ValueError(
                f"Invalid dotted name {name!r}: each part between dots must be "
                "non-empty, without surrounding spaces (as in 'soma.gNa')."
            )
    taken = set(names)
    for name in names:
        parts = name.split(".")
        for i in range(1, len(parts)):
            prefix = ".".join(parts[:i])
            if prefix in taken:
                raise ValueError(
                    f"{prefix!r} is a parameter, so it cannot also be the group "
                    f"of {name!r}."
                )


def _expression_names(item: Any) -> set[str] | None:
    """Names an expression-defined derived parameter uses (None otherwise)."""
    expr = getattr(item, "expression", None)
    return set(Expression(expr).names) if isinstance(expr, str) else None


def _as_size(size: Any) -> int:
    """Accept Python and NumPy integers (not bools) as a size."""
    if isinstance(size, (bool, np.bool_)):
        raise ValueError("Size must be None, an integer, or a tuple.")
    try:
        return operator.index(size)
    except TypeError:
        raise ValueError("Size must be None, an integer, or a tuple.") from None


class ConstraintSamplingError(RuntimeError):
    """Raised when too few draws satisfy the constraints.

    Attributes:
        requested: Number of parameter sets asked for.
        accepted: Number that satisfied the constraints.
        drawn: Number of candidate draws made.
    """

    def __init__(self, requested: int, accepted: int, drawn: int, max_attempts: int):
        self.requested = requested
        self.accepted = accepted
        self.drawn = drawn
        self.acceptance_rate = accepted / drawn if drawn else 0.0
        super().__init__(
            f"Failed to sample {requested} parameter set(s) satisfying the "
            f"constraints after {max_attempts} attempts per set: {accepted} of "
            f"{drawn} candidate draws were accepted (acceptance rate "
            f"{self.acceptance_rate:.4%}). Relax the constraints or raise "
            "max_attempts."
        )


class ParameterBank:
    """A collection of parameters with sampling, constraints and conversions.

    Args:
        parameters: Mapping from names to parameter objects. Its order is the
            bank's canonical order. Dotted names such as ``"soma.gNa"`` put
            parameters in groups (see :meth:`group`). The mapping may also
            hold :class:`~jscip.Setting` objects, which the bank keeps in
            :attr:`settings`.
        constraints: Constraints that valid parameter sets satisfy: callables
            ``f(ps) -> bool``, :class:`~jscip.Constraint` objects or
            expression strings such as ``"a < b"``.
        array_mode: If True, :meth:`sample` and :meth:`design` return plain
            arrays of sampled values instead of ``ParameterSet`` /
            ``DataFrame`` objects. It does not change what arrays contain.
        texnames: Optional TeX display names, keyed by parameter name.
        max_attempts: Rejection-sampling budget: drawing n constrained sets
            may use up to ``max_attempts * n`` candidate draws before a
            :class:`ConstraintSamplingError` is raised. Defaults to 100.
    """

    def __init__(
        self,
        parameters: dict[str, Parameter | Setting] | None = None,
        constraints: Sequence[ConstraintLike | Constraint] | None = None,
        array_mode: bool = False,
        texnames: dict[str, str] | None = None,
        max_attempts: int = 100,
    ) -> None:
        self.parameters: dict[str, Parameter] = {}
        #: Settings by name: fixed options carried by every parameter set.
        self.settings: dict[str, Setting] = {}
        for key, value in (parameters or {}).items():
            if isinstance(value, Setting):
                self.settings[key] = value
            else:
                self.parameters[key] = value
        self.constraints: list[Any] = list(constraints) if constraints else []
        for c in self.constraints:
            as_constraint(c)  # validate early
        self.array_mode = array_mode
        if (
            not isinstance(max_attempts, int)
            or isinstance(max_attempts, bool)
            or max_attempts < 1
        ):
            raise ValueError("max_attempts must be a positive integer.")
        self._max_attempts = max_attempts
        self.texnames = dict(texnames) if texnames is not None else {}

        for key, value in self.parameters.items():
            self._check_parameter(key, value)
        _check_names(self._columns)
        if self.texnames:
            invalid_keys = set(self.texnames) - set(self._columns)
            if invalid_keys:
                raise ValueError(
                    f"texnames contains keys not in parameters: {invalid_keys}. "
                    f"Valid parameter names are: {set(self.parameters)}"
                )

    @staticmethod
    def _check_parameter(key: str, value: Any) -> None:
        if not isinstance(value, _PARAM_CLASSES):
            raise ValueError(
                f"Value for key '{key}' must be an instance of "
                "IndependentScalarParameter, IndependentVectorParameter, "
                "DerivedScalarParameter, or DerivedVectorParameter."
            )

    # ------------------------------------------------------------------ info

    @property
    def max_attempts(self) -> int:
        """Rejection-sampling budget per requested parameter set."""
        return self._max_attempts

    @property
    def names(self) -> list[str]:
        """All parameter names, in canonical order."""
        return list(self.parameters)

    @property
    def _columns(self) -> list[str]:
        """Names in a ParameterSet or DataFrame: parameters, then settings."""
        return [*self.parameters, *self.settings]

    def _scope(self) -> set[str]:
        """Names expressions may use (they win over constants such as e)."""
        return set(self._columns)

    @property
    def sampled(self) -> list[str]:
        """Names of sampled parameters, in canonical order."""
        return [k for k, p in self.parameters.items() if p.is_sampled]

    @property
    def sampled_indices(self) -> list[int]:
        """Positions of sampled parameters within :attr:`names`."""
        return [i for i, p in enumerate(self.parameters.values()) if p.is_sampled]

    @property
    def independent_names(self) -> list[str]:
        """Names of independent (fixed or sampled) parameters."""
        return [
            k
            for k, p in self.parameters.items()
            if isinstance(p, (IndependentScalarParameter, IndependentVectorParameter))
        ]

    @property
    def derived_names(self) -> list[str]:
        """Names of derived parameters."""
        return [
            k
            for k, p in self.parameters.items()
            if isinstance(p, (DerivedScalarParameter, DerivedVectorParameter))
        ]

    @property
    def vector_names(self) -> list[str]:
        """Names of independent vector parameters."""
        return [
            k
            for k, p in self.parameters.items()
            if isinstance(p, IndependentVectorParameter)
        ]

    def _sampled_params(self) -> list[tuple[str, Independent]]:
        out: list[tuple[str, Independent]] = []
        for k, p in self.parameters.items():
            if p.is_sampled:
                assert isinstance(
                    p, (IndependentScalarParameter, IndependentVectorParameter)
                )
                out.append((k, p))
        return out

    @property
    def dim(self) -> int:
        """Width of the sampled-values array (vectors count per element)."""
        return sum(
            p.size if isinstance(p, IndependentVectorParameter) else 1
            for _, p in self._sampled_params()
        )

    @property
    def dim_names(self) -> list[str]:
        """A name for each column of the sampled-values array."""
        out: list[str] = []
        for k, p in self._sampled_params():
            if isinstance(p, IndependentVectorParameter):
                out.extend(f"{k}[{i}]" for i in range(p.size))
            else:
                out.append(k)
        return out

    def _dim_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lows: list[float] = []
        highs: list[float] = []
        for _, p in self._sampled_params():
            if isinstance(p, IndependentVectorParameter):
                lo, hi = p.bounds
                lows.extend(np.asarray(lo, dtype=float))
                highs.extend(np.asarray(hi, dtype=float))
            else:
                lo_s, hi_s = p.bounds
                lows.append(float(lo_s))
                highs.append(float(hi_s))
        return np.array(lows, dtype=float), np.array(highs, dtype=float)

    @property
    def lower_bounds(self) -> np.ndarray:
        """Lowest value of each sampled dimension.

        This is the range when one is set, otherwise the support of the
        parameter's distribution, which may be ``-inf``.
        """
        return self._dim_bounds()[0]

    @property
    def upper_bounds(self) -> np.ndarray:
        """Highest value of each sampled dimension (may be ``inf``)."""
        return self._dim_bounds()[1]

    @property
    def sampled_texnames(self) -> list[str]:
        """TeX names of sampled parameters (falling back to their names)."""
        return [self.texnames.get(key, key) for key in self.sampled]

    @property
    def groups(self) -> list[str]:
        """Top-level groups, in order of first appearance.

        A dotted name such as ``"soma.gNa"`` puts a parameter in group
        ``"soma"`` (and ``"dend.Ih.gbar"`` in ``"dend"`` and ``"dend.Ih"``).
        Names without a dot belong to no group.
        """
        out: dict[str, None] = {}
        for name in self._columns:
            if "." in name:
                out[name.split(".", 1)[0]] = None
        return list(out)

    def group(self, name: str) -> ParameterBank:
        """A new bank holding the members of group ``name``.

        Members keep their full names (``"soma.gNa"``), so values from the
        group's bank fit straight back into this one, for example with
        :meth:`fix`. The result is a copy: changing it does not change this
        bank.

        Settings in the group come along too. Derived members come along
        when everything they use is in the group;
        a derived member defined by a Python callable always comes along (its
        inputs cannot be checked). Constraints come along when they are
        expressions that use only the group's parameters; callable
        constraints are left out.

        Args:
            name: A group, such as ``"soma"`` or ``"dend.Ih"``.

        Raises:
            KeyError: If no parameter is in the group.
        """
        members = [k for k in self.names if _in_group(k, name)]
        settings = {k: s.copy() for k, s in self.settings.items() if _in_group(k, name)}
        if not members and not settings:
            raise KeyError(
                f"No group {name!r} in the bank; its groups are: "
                f"{', '.join(self.groups)}."
            )
        outside = set(self._columns) - set(members) - set(settings)
        params: dict[str, Parameter] = {k: self.parameters[k].copy() for k in members}
        # Drop derived members that use outside names, until none is left
        # (one may use another derived member that was dropped).
        changed = True
        while changed:
            changed = False
            for key, p in list(params.items()):
                uses = _expression_names(p)
                if uses is not None and outside & uses:
                    del params[key]
                    outside.add(key)
                    changed = True
        constraints = []
        for c in self.constraints:
            uses = _expression_names(as_constraint(c))
            if uses is not None and not outside & uses:
                constraints.append(c)
        return ParameterBank(
            {**params, **settings},
            constraints=constraints,
            array_mode=self.array_mode,
            texnames={
                k: v for k, v in self.texnames.items() if k in params or k in settings
            },
            max_attempts=self._max_attempts,
        )

    def __repr__(self) -> str:
        settings = f", settings={self.settings}" if self.settings else ""
        return (
            f"ParameterBank(parameters={self.parameters}, "
            f"constraints={self.constraints}{settings})"
        )

    def __contains__(self, key: object) -> bool:
        return key in self.parameters

    def __len__(self) -> int:
        return len(self.parameters)

    def __iter__(self) -> Iterator[str]:
        return iter(self.parameters)

    def __getitem__(self, key: str) -> Parameter:
        if key in self.parameters:
            return self.parameters[key]
        raise KeyError(f"Parameter '{key}' not found in the bank.")

    # -------------------------------------------------------------- editing

    def copy(self) -> ParameterBank:
        """Return a copy (parameters and settings are copied; constraints are
        shared)."""
        return ParameterBank(
            parameters={
                **{k: v.copy() for k, v in self.parameters.items()},
                **{k: s.copy() for k, s in self.settings.items()},
            },
            constraints=list(self.constraints),
            array_mode=self.array_mode,
            texnames=dict(self.texnames),
            max_attempts=self._max_attempts,
        )

    def get_value(self, key: str) -> Any:
        """The fixed/default ``value`` of an independent parameter or setting."""
        if key in self.settings:
            return self.settings[key].value
        if key not in self.parameters:
            raise KeyError(f"Parameter '{key}' not found in the bank.")
        param = self.parameters[key]
        if isinstance(param, (IndependentScalarParameter, IndependentVectorParameter)):
            return param.value
        raise ValueError(
            f"Parameter '{key}' is a derived parameter and has no fixed value."
        )

    def merge(
        self,
        other: ParameterBank,
        on_collision: Literal["error", "overwrite", "underwrite"] = "error",
    ) -> None:
        """Merge another bank into this one in place.

        Parameters and settings from ``other`` are copied in; its constraints
        are appended.

        Args:
            other: The bank to merge in.
            on_collision: For names in both banks: ``"error"`` (default)
                raises ``KeyError``, ``"overwrite"`` takes ``other``'s
                parameter, ``"underwrite"`` keeps this bank's.
        """
        if not isinstance(other, ParameterBank):
            raise ValueError("Other must be an instance of ParameterBank.")
        if on_collision not in ("error", "overwrite", "underwrite"):
            raise ValueError(
                "on_collision must be one of 'error', 'overwrite', or 'underwrite'."
            )
        conflicts = set(self._columns) & set(other._columns)
        if on_collision == "error" and conflicts:
            raise KeyError(
                "Cannot merge ParameterBank: parameter(s) already exist: "
                f"{sorted(conflicts)}"
            )
        mine = dict(zip(self._columns, self._items(), strict=True))
        for key, value in zip(other._columns, other._items(), strict=True):
            if on_collision == "underwrite" and key in conflicts:
                continue
            mine[key] = value.copy()
        _check_names(list(mine))
        self.parameters = {}
        self.settings = {}
        for key, item in mine.items():
            if isinstance(item, Setting):
                self.settings[key] = item
            else:
                self.parameters[key] = item
        self.constraints.extend(other.constraints)

    def _select(self, selection: str | Sequence[str]) -> list[str]:
        """Parameter names matched by names or groups, in canonical order."""
        items = [selection] if isinstance(selection, str) else list(selection)
        chosen: set[str] = set()
        for item in items:
            found = [k for k in self.names if k == item or _in_group(k, item)]
            if not found:
                raise KeyError(
                    f"{item!r} is neither a parameter nor a group of the bank "
                    f"(groups: {', '.join(self.groups) or 'none'})."
                )
            chosen.update(found)
        return [k for k in self.names if k in chosen]

    def fix(
        self,
        selection: str | Sequence[str],
        values: Mapping[str, Any] | None = None,
    ) -> ParameterBank:
        """A new bank in which the selected parameters are not sampled.

        Use it to explore a subset: the fixed parameters keep a value while
        samplers, designs and every adapter see only the rest
        (:attr:`dim` shrinks). Fixed parameters keep their range and prior,
        so the new bank saves and loads them.

        Args:
            selection: A parameter name or group (``"dend"``), or a list of
                them. Derived parameters in it are ignored.
            values: Values for the newly fixed parameters, for example the
                best ``ParameterSet`` of an earlier fit. Names it does not
                hold keep their ``value``; names in the bank but not
                selected are ignored. Defaults to each ``value``.

        Raises:
            KeyError: If a selection or a key of ``values`` is not in the
                bank.
            ValueError: If a value lies outside the parameter's range.
        """
        return self._fixed(self._select(selection), values)

    def free(
        self,
        selection: str | Sequence[str],
        values: Mapping[str, Any] | None = None,
    ) -> ParameterBank:
        """A new bank in which only the selected parameters are sampled.

        Every sampled parameter outside ``selection`` is fixed, as with
        :meth:`fix`. Parameters inside it keep their status, so one that was
        already fixed stays fixed.

        Args:
            selection: A parameter name or group, or a list of them.
            values: Values for the parameters this fixes (see :meth:`fix`).
        """
        keep = set(self._select(selection))
        return self._fixed([k for k in self.sampled if k not in keep], values)

    def _fixed(
        self, names: list[str], values: Mapping[str, Any] | None
    ) -> ParameterBank:
        values = {} if values is None else dict(values)
        unknown = [k for k in values if k not in self._columns]
        if unknown:
            raise KeyError(f"values has names that are not in the bank: {unknown}.")
        out = self.copy()
        for name in names:
            p = out.parameters[name]
            if isinstance(p, (DerivedScalarParameter, DerivedVectorParameter)):
                continue
            value = values.get(name, p.value)
            out.parameters[name] = p._replace(is_sampled=False, value=value)
        return out

    def _items(self) -> list[Parameter | Setting]:
        return [*self.parameters.values(), *self.settings.values()]

    def add_parameter(self, name: str, parameter: Parameter | Setting) -> None:
        """Add a parameter at the end of the canonical order, or a setting."""
        if name in self.parameters or name in self.settings:
            raise KeyError(f"Parameter '{name}' already exists in the bank.")
        if isinstance(parameter, Setting):
            _check_names([*self._columns, name])
            self.settings[name] = parameter
            return
        self._check_parameter(name, parameter)
        _check_names([*self._columns, name])
        self.parameters[name] = parameter

    def add_constraint(
        self, constraint: ConstraintLike | Constraint, vectorized: bool = False
    ) -> None:
        """Add a constraint.

        Args:
            constraint: A callable, a :class:`~jscip.Constraint` or an
                expression string.
            vectorized: Mark a callable as taking a whole ``DataFrame``.
        """
        if isinstance(constraint, (str, Constraint)):
            as_constraint(constraint)  # validate
            self.constraints.append(constraint)
            return
        if not callable(constraint):
            raise ValueError("Constraint must be a callable function.")
        self.constraints.append(
            Constraint(constraint, vectorized=True) if vectorized else constraint
        )

    def get_constraints(self) -> list[Any]:
        """The bank's constraints."""
        return self.constraints

    # -------------------------------------------------------- batch internals

    def _fixed_column(self, param: Independent, n: int) -> np.ndarray:
        if isinstance(param, IndependentVectorParameter):
            return np.tile(param.value, (n, 1))
        return cast_array(np.full(n, param.value), param.param_type)

    def _independent_batch(self, n: int, rng: np.random.Generator) -> Batch:
        cols: dict[str, np.ndarray] = {}
        for name in self.independent_names:
            param = self.parameters[name]
            assert isinstance(
                param, (IndependentScalarParameter, IndependentVectorParameter)
            )
            if param.is_sampled:
                cols[name] = np.asarray(param.sample(n, rng))
            else:
                cols[name] = self._fixed_column(param, n)
        return Batch(cols, n)

    def _present_order(self, batch: Batch) -> list[str]:
        return [k for k in self._columns if k in batch.columns]

    def _compute_derived_column(self, name: str, batch: Batch) -> np.ndarray:
        param = self.parameters[name]
        n = len(batch)
        if isinstance(param, DerivedVectorParameter):
            rows = batch.rows(self._present_order(batch))
            if n == 0:
                return np.empty((0,) + param.output_shape)
            return np.stack([param.compute(ps) for ps in rows])
        assert isinstance(param, DerivedScalarParameter)
        if param.expression is not None:
            assert isinstance(param.function, Expression)
            values = param.function.evaluate_batch(
                batch.columns, n, scope=self._scope()
            )
        elif param.vectorized:
            values = np.asarray(param.function(batch.frame(self._present_order(batch))))
        else:
            rows = batch.rows(self._present_order(batch))
            values = np.asarray([param.compute(ps) for ps in rows])
        if values.ndim == 0:
            values = np.full(n, values.item())
        if values.shape != (n,):
            raise ValueError(
                f"Derived parameter {name!r} returned shape {values.shape}, "
                f"expected ({n},)."
            )
        if param.param_type is not None:
            values = cast_array(values, param.param_type)
        return values

    def _add_settings(self, batch: Batch) -> Batch:
        for name, setting in self.settings.items():
            value = setting.value
            batch.columns[name] = np.full(
                len(batch), value, dtype=object if value is None else None
            )
        return batch

    def _complete(self, batch: Batch) -> Batch:
        """Add settings and derived columns (derived may use derived)."""
        self._add_settings(batch)
        pending = self.derived_names
        while pending:
            deferred: list[str] = []
            last_error: Exception | None = None
            for name in pending:
                try:
                    batch.columns[name] = self._compute_derived_column(name, batch)
                except (KeyError, AttributeError) as e:
                    # ps["x"] raises KeyError, ps.x raises AttributeError.
                    if isinstance(e, AttributeError):
                        key = getattr(e, "name", None)
                        if key not in pending:
                            raise
                    else:
                        key = e.args[0] if e.args else None
                    if key in pending:
                        deferred.append(name)
                        last_error = e
                    elif key not in batch.columns and isinstance(key, str):
                        raise KeyError(
                            f"Derived parameter {name!r} uses {key!r}, which is "
                            "not a parameter in the bank."
                        ) from e
                    else:
                        raise
            if len(deferred) == len(pending):
                raise ValueError(
                    f"Cannot compute derived parameters {deferred}: they depend "
                    "on each other in a cycle."
                ) from last_error
            pending = deferred
        return batch

    def _feasible(self, batch: Batch) -> np.ndarray:
        mask = np.ones(len(batch), dtype=bool)
        if not self.constraints or len(batch) == 0:
            return mask
        return np.all(self._constraint_matrix(batch), axis=1)

    def _constraint_matrix(self, batch: Batch) -> np.ndarray:
        out = np.ones((len(batch), len(self.constraints)), dtype=bool)
        if len(batch) == 0:
            return out
        order = self._present_order(batch)
        scope = self._scope()
        for j, c in enumerate(self.constraints):
            out[:, j] = as_constraint(c).evaluate(batch, order, scope)
        return out

    def evaluate_constraints(self, x: Any) -> np.ndarray:
        """Each constraint's result for each parameter set.

        Args:
            x: Anything :meth:`log_prob` accepts (arrays of sampled values,
                ``ParameterSet``s, a ``DataFrame``).

        Returns:
            Boolean array of shape ``(n, n_constraints)``, or
            ``(n_constraints,)`` for a single set. Ranges and priors are not
            checked here; use :meth:`log_prob` for that.
        """
        batch, single = self._to_batch(x)
        out = self._constraint_matrix(batch)
        return out[0] if single else out

    def constraint_violations(self, x: Any) -> np.ndarray:
        """How far each parameter set is from satisfying each constraint.

        Optimizers that handle constraints ``g(x) <= 0`` can use these
        directly. A value is ``<= 0`` exactly where
        :meth:`evaluate_constraints` is True, and positive elsewhere.

        Expression strings (also inside a :class:`~jscip.Constraint`) give
        real amounts, in the units of the expression:

        * ``a < b`` and ``a <= b`` give ``a - b``; ``a > b`` and ``a >= b``
          give ``b - a``; ``a == b`` gives ``abs(a - b)``.
        * ``and`` and chains such as ``0 < a < b`` give the largest amount,
          ``or`` the smallest, and ``not`` flips the comparison.
        * Anything else (``a != b``, a conditional, a function call used as a
          condition) gives 1 when violated and 0 when satisfied.

        Python callables, vectorized or not, only answer yes or no, so they
        also give 1 or 0. An amount that cannot be computed (NaN) on a
        violated row is ``inf``.

        Args:
            x: Anything :meth:`log_prob` accepts.

        Returns:
            Float array of shape ``(n, n_constraints)``, or
            ``(n_constraints,)`` for a single set. Ranges and priors are not
            checked here.
        """
        batch, single = self._to_batch(x)
        out = np.zeros((len(batch), len(self.constraints)))
        if len(batch):
            order = self._present_order(batch)
            scope = self._scope()
            for j, c in enumerate(self.constraints):
                out[:, j] = as_constraint(c).violation(batch, order, scope)
        return out[0] if single else out

    def is_feasible(self, x: Any) -> Any:
        """Whether each parameter set satisfies every constraint.

        Returns a bool for a single set, otherwise a boolean array of length n.
        Ranges and priors are not checked; use :meth:`log_prob` for that.
        """
        batch, single = self._to_batch(x)
        mask = np.all(self._constraint_matrix(batch), axis=1)
        return bool(mask[0]) if single else mask

    @property
    def log_scale_mask(self) -> np.ndarray:
        """Per sampled dimension: True where the parameter has ``scale="log"``."""
        from .transforms import dim_info

        return dim_info(self)[2]

    @property
    def integer_mask(self) -> np.ndarray:
        """Per sampled dimension: True for int and bool parameters."""
        from .transforms import dim_info

        return dim_info(self)[3]

    def _draw(self, n: int, rng: np.random.Generator) -> Batch:
        """Draw n complete parameter sets that satisfy the constraints."""
        if not self.constraints or n == 0:
            return self._complete(self._independent_batch(n, rng))
        budget = self._max_attempts * n
        parts: list[Batch] = []
        accepted = 0
        drawn = 0
        batch_size = n
        while accepted < n:
            if drawn >= budget:
                raise ConstraintSamplingError(n, accepted, drawn, self._max_attempts)
            m = max(1, min(batch_size, budget - drawn))
            batch = self._complete(self._independent_batch(m, rng))
            mask = self._feasible(batch)
            drawn += m
            parts.append(batch.take(mask))
            accepted += int(mask.sum())
            rate = accepted / drawn
            need = n - accepted
            batch_size = math.ceil(1.2 * need / max(rate, 1.0 / self._max_attempts))
            batch_size = min(batch_size, max(n, MAX_BATCH_ROWS))
        logger.debug("Constrained sampling: accepted %d of %d draws", accepted, drawn)
        full = Batch.concat(parts)
        return full.take(np.arange(n))

    # ----------------------------------------------------------- conversions

    def _batch_to_array(self, batch: Batch) -> np.ndarray:
        blocks = []
        for name, p in self._sampled_params():
            col = np.asarray(batch.columns[name], dtype=float)
            # An explicit width: reshape(0, -1) fails for an empty batch.
            width = p.size if isinstance(p, IndependentVectorParameter) else 1
            blocks.append(col.reshape(len(batch), width))
        if not blocks:
            return np.empty((len(batch), 0))
        return np.hstack(blocks)

    @staticmethod
    def _maybe_cast(values: Any, param: Independent, cast: bool) -> np.ndarray:
        if cast:
            return cast_array(values, param.param_type)
        return np.asarray(values, dtype=float)

    def _cast_independents(self, batch: Batch) -> Batch:
        for name in self.independent_names:
            param = self.parameters[name]
            assert isinstance(
                param, (IndependentScalarParameter, IndependentVectorParameter)
            )
            batch.columns[name] = cast_array(batch.columns[name], param.param_type)
        return batch

    def _array_to_batch(
        self, theta: np.ndarray, complete: bool = True, cast: bool = True
    ) -> Batch:
        theta = np.asarray(theta, dtype=float)
        if theta.ndim != 2 or theta.shape[1] != self.dim:
            raise ValueError(
                f"Array has shape {theta.shape}; expected (n, {self.dim}) "
                f"with columns {self.dim_names}."
            )
        n = theta.shape[0]
        cols: dict[str, np.ndarray] = {}
        j = 0
        for name in self.independent_names:
            param = self.parameters[name]
            assert isinstance(
                param, (IndependentScalarParameter, IndependentVectorParameter)
            )
            if not param.is_sampled:
                cols[name] = self._fixed_column(param, n)
            elif isinstance(param, IndependentVectorParameter):
                cols[name] = self._maybe_cast(theta[:, j : j + param.size], param, cast)
                j += param.size
            else:
                cols[name] = self._maybe_cast(theta[:, j], param, cast)
                j += 1
        batch = Batch(cols, n)
        return self._complete(batch) if complete else batch

    def _records_to_batch(
        self, records: Sequence[Any], complete: bool = True, cast: bool = True
    ) -> Batch:
        """Build a batch from mappings (ParameterSets, dicts, DataFrame rows)."""
        n = len(records)
        cols: dict[str, np.ndarray] = {}
        for name in self.independent_names:
            param = self.parameters[name]
            assert isinstance(
                param, (IndependentScalarParameter, IndependentVectorParameter)
            )
            present = [name in r for r in records]
            if all(present):
                values = [r[name] for r in records]
                if isinstance(param, IndependentVectorParameter):
                    arr = (
                        np.stack([np.asarray(v) for v in values])
                        if n
                        else np.empty((0, param.size))
                    )
                else:
                    arr = np.asarray(values)
                cols[name] = self._maybe_cast(arr, param, cast)
            elif param.is_sampled:
                raise KeyError(f"Sampled parameter {name!r} is missing from the input.")
            else:
                cols[name] = self._fixed_column(param, n)
        batch = Batch(cols, n)
        return self._complete(batch) if complete else batch

    def _frame_to_batch(
        self, df: pd.DataFrame, complete: bool = True, cast: bool = True
    ) -> Batch:
        n = len(df)
        cols: dict[str, np.ndarray] = {}
        for name in self.independent_names:
            param = self.parameters[name]
            assert isinstance(
                param, (IndependentScalarParameter, IndependentVectorParameter)
            )
            if name in df.columns:
                if isinstance(param, IndependentVectorParameter):
                    values = df[name].to_list()
                    arr = (
                        np.stack([np.asarray(v) for v in values])
                        if n
                        else np.empty((0, param.size))
                    )
                else:
                    arr = df[name].to_numpy()
                cols[name] = self._maybe_cast(arr, param, cast)
            elif param.is_sampled:
                raise KeyError(
                    f"Sampled parameter {name!r} is missing from the DataFrame."
                )
            else:
                cols[name] = self._fixed_column(param, n)
        batch = Batch(cols, n)
        return self._complete(batch) if complete else batch

    def _to_batch(
        self, data: Any, complete: bool = True, cast: bool = True
    ) -> tuple[Batch, bool]:
        """Convert any supported input to a batch; also report if it was single."""
        if isinstance(data, ParameterSet):
            return self._records_to_batch([data], complete, cast), True
        if isinstance(data, pd.DataFrame):
            return self._frame_to_batch(data, complete, cast), False
        if isinstance(data, np.ndarray):
            if data.ndim == 1:
                return self._array_to_batch(data[None, :], complete, cast), True
            if data.ndim == 2:
                return self._array_to_batch(data, complete, cast), False
            raise ValueError("Arrays must be 1D or 2D.")
        if isinstance(data, list):
            if data and all(isinstance(x, ParameterSet) for x in data):
                return self._records_to_batch(data, complete, cast), False
            raise ValueError("Lists must contain ParameterSet objects.")
        raise ValueError(
            "Input must be a ParameterSet, a list of ParameterSets, a DataFrame "
            "or a numpy array."
        )

    def _output(self, batch: Batch, size: int | tuple[int, ...] | None) -> Any:
        if self.array_mode:
            arr = self._batch_to_array(batch)
            if size is None:
                return arr[0]
            if isinstance(size, tuple):
                return arr.reshape(size + (self.dim,))
            return arr
        if size is None:
            return batch.row(0, self._columns)
        return self._batch_frame(batch)

    def _batch_frame(self, batch: Batch) -> pd.DataFrame:
        return batch.frame(self._columns)

    def to_array(self, data: Any) -> np.ndarray:
        """Sampled values of ``data`` as an array.

        Args:
            data: A ``ParameterSet`` (gives shape ``(dim,)``), a list of them
                or a ``DataFrame`` (gives shape ``(n, dim)``), or an array
                (returned as float after a shape check).
        """
        if isinstance(data, np.ndarray):
            arr = np.asarray(data, dtype=float)
            if arr.shape[-1] != self.dim or arr.ndim not in (1, 2):
                raise ValueError(
                    f"Array has shape {arr.shape}; expected width {self.dim}."
                )
            return arr
        batch, single = self._to_batch(data, complete=False)
        arr = self._batch_to_array(batch)
        return arr[0] if single else arr

    def get_default_values(self, return_array: bool | None = None) -> Any:
        """The parameter set made of every independent parameter's ``value``.

        Args:
            return_array: Return the sampled-values array instead of a
                ``ParameterSet``. Defaults to ``array_mode``.
        """
        if return_array is None:
            return_array = self.array_mode
        if not isinstance(return_array, bool):
            raise ValueError("return_array must be a boolean value.")
        cols: dict[str, np.ndarray] = {}
        for name in self.independent_names:
            param = self.parameters[name]
            assert isinstance(
                param, (IndependentScalarParameter, IndependentVectorParameter)
            )
            cols[name] = self._fixed_column(param, 1)
        batch = self._complete(Batch(cols, 1))
        if return_array:
            return self._batch_to_array(batch)[0]
        return batch.row(0, self._columns)

    def instance_to_array(self, input: ParameterSet | list[ParameterSet]) -> np.ndarray:
        """Sampled values of one ``ParameterSet`` (1D) or a list of them (2D)."""
        if not isinstance(input, (ParameterSet, list)):
            raise ValueError("Input must be a ParameterSet or a list of ParameterSets.")
        return self.to_array(input)

    def dataframe_to_array(self, df: pd.DataFrame) -> np.ndarray:
        """Sampled values of each row of ``df``, shape ``(n, dim)``."""
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame.")
        return self.to_array(df)

    def array_to_instance(self, theta: np.ndarray) -> ParameterSet:
        """Build a full ``ParameterSet`` from a sampled-values array.

        Args:
            theta: 1D array of length :attr:`dim` (see the module docstring
                for the layout).

        Returns:
            ParameterSet with fixed values filled in and derived values
            computed.
        """
        if isinstance(theta, (list, tuple)):
            theta = np.asarray(theta, dtype=float)
        if not isinstance(theta, np.ndarray):
            raise ValueError(
                "Input must be a numpy array or a list, instead got: "
                + str(type(theta))
            )
        if theta.ndim != 1 or theta.shape[0] != self.dim:
            raise ValueError(
                f"Array length {theta.shape} does not match expected theta "
                f"dimensions {self.dim} ({self.dim_names})."
            )
        return self._array_to_batch(theta[None, :]).row(0, self._columns)

    def array_to_dataframe(self, theta: np.ndarray) -> pd.DataFrame:
        """Build a ``DataFrame`` of full parameter sets from a 2D array."""
        return self._batch_frame(self._array_to_batch(np.atleast_2d(theta)))

    def instances_to_dataframe(self, instances: list[ParameterSet]) -> pd.DataFrame:
        """Convert ``ParameterSet`` objects to a ``DataFrame``.

        Columns follow the canonical order, then the settings (the bank's
        values). Int and bool parameters keep their dtypes; vector parameters
        are object columns of arrays.
        """
        if not isinstance(instances, list):
            raise ValueError("Instances must be a list of ParameterSet objects.")
        if not instances:
            raise ValueError("Instances list cannot be empty.")
        if not all(isinstance(i, ParameterSet) for i in instances):
            raise ValueError("All items in instances must be ParameterSet objects.")
        cols: dict[str, np.ndarray] = {}
        for name in self.names:
            param = self.parameters[name]
            values = [inst[name] for inst in instances]
            if isinstance(param, (IndependentVectorParameter, DerivedVectorParameter)):
                cols[name] = np.stack([np.asarray(v) for v in values])
            else:
                arr = np.asarray(values)
                ptype = getattr(param, "param_type", None)
                cols[name] = cast_array(arr, ptype) if ptype else arr
        batch = Batch(cols, len(instances))
        return self._add_settings(batch).frame(self._columns)

    def order(self, instance: ParameterSet) -> ParameterSet:
        """Reindex a ``ParameterSet`` to the canonical order."""
        if not isinstance(instance, ParameterSet):
            raise ValueError("Input must be an instance of ParameterSet.")
        try:
            return instance.reindex(
                self.names + [k for k in self.settings if k in instance.index]
            )
        except Exception as e:
            raise ValueError("Error reordering parameters: " + str(e)) from e

    # -------------------------------------------------------------- sampling

    def sample(
        self,
        size: int | tuple[int, ...] | None = None,
        *,
        seed: SeedLike = None,
        rng: SeedLike = None,
    ) -> Any:
        """Draw parameter sets from the prior, subject to the constraints.

        All parameters are drawn in batches (n values per parameter at once).
        With constraints, whole batches are drawn and rejected until ``size``
        sets pass, within the ``max_attempts`` budget.

        Args:
            size: ``None`` for one set, an int for a batch, or (with
                ``array_mode``) a tuple shape.
            seed: Seed (int or ``SeedSequence``) for reproducible draws.
            rng: A ``numpy.random.Generator`` to draw from (advances it).

        Returns:
            With ``array_mode`` False: a ``ParameterSet`` (``size=None``) or
            a ``DataFrame``. With ``array_mode`` True: an array of shape
            ``(dim,)``, ``(size, dim)`` or ``size + (dim,)``.

        Raises:
            ConstraintSamplingError: If the constraints reject too many
                draws.
        """
        if size is not None and not isinstance(size, tuple):
            size = _as_size(size)
        if isinstance(size, tuple):
            if len(size) > 1 and not self.array_mode:
                raise ValueError(
                    "Multiple dimensions are only supported for array_mode."
                )
            size = tuple(_as_size(k) for k in size)
            n = int(np.prod(size))
            if len(size) == 1:
                size = size[0]
        else:
            n = 1 if size is None else size
        if n < 0:
            raise ValueError("Size must be non-negative.")
        generator = resolve_rng(seed, rng)
        batch = self._draw(n, generator)
        return self._output(batch, size)

    def log_prob(self, input: Any) -> Any:
        """Log prior density of parameter sets.

        The log prior is the sum, over sampled parameters, of each
        parameter's log density (or log mass): its distribution truncated
        to its range and renormalized. It is ``-inf`` outside a parameter's
        support and for sets that violate a constraint. Constraints are not
        renormalized. Fixed parameters do not contribute.

        The density is with respect to each parameter's own value, also for
        ``scale="log"`` parameters (a ``loguniform`` prior is ``1 / x``, not
        flat). A sampler that works in unit or log coordinates must add the
        Jacobian of its transform itself.

        Args:
            input: A ``ParameterSet``, a list of them, a ``DataFrame``, or an
                array of sampled values with shape ``(dim,)`` or
                ``(n, dim)``.

        Returns:
            A float for a ``ParameterSet`` or 1D array, otherwise an array
            of length n.
        """
        # Keep raw values so a non-integer int value scores -inf, not rounded.
        batch, single = self._to_batch(input, complete=False, cast=False)
        lp = np.zeros(len(batch))
        for name, param in self._sampled_params():
            lp += param.log_prob(batch.columns[name])
        if self.constraints:
            finite = np.flatnonzero(lp > -np.inf)
            if finite.size:
                sub = self._complete(self._cast_independents(batch.take(finite)))
                lp[finite[~self._feasible(sub)]] = -np.inf
        return float(lp[0]) if single else lp

    # ------------------------------------------------- transforms and design

    def to_unit(self, x: Any) -> np.ndarray:
        """Map sampled values to the unit cube [0, 1]^dim.

        Each dimension is scaled linearly between its bounds, or linearly in
        ``log10`` for ``scale="log"`` parameters. Every sampled dimension
        needs finite bounds (a range).

        Args:
            x: Array of shape ``(dim,)`` or ``(n, dim)``, or anything
                :meth:`to_array` accepts.
        """
        from .transforms import to_unit

        return to_unit(self, x)

    def from_unit(self, u: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`to_unit`; int and bool dimensions are rounded."""
        from .transforms import from_unit

        return from_unit(self, u)

    def design(
        self,
        n: int,
        method: Literal["sobol", "lhs", "halton", "grid"] = "sobol",
        *,
        seed: SeedLike = None,
        rng: SeedLike = None,
        scramble: bool = True,
        drop_infeasible: bool = True,
    ) -> Any:
        """A space-filling design over the sampled parameters.

        See :func:`jscip.design.design` for details.
        """
        from .design import design

        return design(
            self,
            n,
            method=method,
            rng=resolve_rng(seed, rng),
            scramble=scramble,
            drop_infeasible=drop_infeasible,
        )

    def compute_hypergrid(self) -> list[ParameterSet]:
        """Cartesian product of the ``grid_points`` of sampled scalars.

        Sampled parameters without ``grid_points`` keep their ``value``.
        Constraints are not applied.

        Raises:
            ValueError: If no sampled parameter has ``grid_points`` or a
                sampled vector parameter exists.
        """
        from .design import hypergrid

        return hypergrid(self)

    def _generate_grid_points(self, param: IndependentScalarParameter) -> list[Any]:
        from .design import scalar_grid_points

        return scalar_grid_points(param)

    # ------------------------------------------------------- serialization

    def to_dict(self, callables: Literal["error", "skip"] = "error") -> dict[str, Any]:
        """Describe the bank as a JSON-compatible dict.

        Derived parameters and constraints written as expression strings are
        included. Python callables cannot be saved: by default they raise
        ``ValueError``; with ``callables="skip"`` they are left out (and
        logged) and must be re-attached after loading.
        """
        from .io import bank_to_dict

        return bank_to_dict(self, callables=callables)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParameterBank:
        """Build a bank from :meth:`to_dict` output.

        Expression strings are parsed by the safe evaluator in
        :mod:`jscip.expressions`; nothing is passed to ``eval``.
        """
        from .io import bank_from_dict

        return bank_from_dict(data)

    def to_json(
        self, path: Any = None, callables: Literal["error", "skip"] = "error"
    ) -> str:
        """Serialize to JSON; also write it to ``path`` if given."""
        from .io import to_json

        return to_json(self, path, callables=callables)

    @classmethod
    def from_json(cls, source: Any) -> ParameterBank:
        """Load from a JSON string or a path to a JSON file."""
        from .io import from_json

        return from_json(source)

    def to_yaml(
        self, path: Any = None, callables: Literal["error", "skip"] = "error"
    ) -> str:
        """Serialize to YAML (needs the ``yaml`` extra)."""
        from .io import to_yaml

        return to_yaml(self, path, callables=callables)

    @classmethod
    def from_yaml(cls, source: Any) -> ParameterBank:
        """Load from a YAML string or path (needs the ``yaml`` extra)."""
        from .io import from_yaml

        return from_yaml(source)

    def pretty_print(self) -> None:
        """Print a human-readable summary."""
        print("ParameterBank:")
        print("----------------")
        for name, param in self.parameters.items():
            print(f"{name}: {param}")
        if self.settings:
            print("Settings:")
            print("----------------")
            for name, setting in self.settings.items():
                print(f"{name}: {setting}")
        print("Constraints:")
        print("----------------")
        for constraint in self.constraints:
            print(constraint)


__all__ = ["ConstraintSamplingError", "ParameterBank", "resolve_rng"]
