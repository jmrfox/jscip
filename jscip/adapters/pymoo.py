"""Multi-objective optimization of a ParameterBank with pymoo.

:class:`BankProblem` turns a bank and an objective function into a pymoo
problem, so pymoo's algorithms (NSGA-II, NSGA-III, ...) can search the bank's
sampled parameters::

    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.optimize import minimize

    problem = BankProblem(bank, objective, n_obj=2)
    algorithm = NSGA2(
        pop_size=100,
        sampling=initial_population(problem, 100, seed=1),
        repair=IntegerRepair(),
    )
    res = minimize(problem, algorithm, ("n_gen", 50), seed=1)
    front = result_to_dataframe(bank, res)

Variables
    pymoo sees one variable per sampled dimension. With ``space="unit"`` (the
    default) each one runs from 0 to 1 and :meth:`ParameterBank.from_unit`
    maps it to a value, in ``log10`` for ``scale="log"`` parameters. With
    ``space="raw"`` the variables are the values themselves.

Constraints
    Bank constraints fill pymoo's ``G`` (``<= 0`` is feasible) through
    :meth:`ParameterBank.constraint_violations`. Expression strings give real
    amounts (``"a < b"`` gives ``a - b``); Python callables give 1 when
    violated and 0 when satisfied. Some algorithms, such as MOEA/D, refuse
    problems with constraints; see ``n_constr_from_bank``.

Integers
    Int and bool parameters are handled by **rounding**, not by pymoo's mixed
    variables, so pymoo's real-valued algorithms work. The objective, the
    constraints and :func:`result_to_dataframe` always see whole numbers. Add
    :class:`IntegerRepair` to the algorithm to round the population as well,
    so it does not spend evaluations on points that round to the same values.

This module needs pymoo: ``pip install jscip[pymoo]``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from .._rng import SeedLike, resolve_rng
from ..bank import ParameterBank

try:
    from pymoo.core.population import Population
    from pymoo.core.problem import Problem
    from pymoo.core.repair import Repair
except ImportError as e:
    raise ImportError(
        "jscip.adapters.pymoo needs pymoo. Install it with: pip install jscip[pymoo]"
    ) from e

Space = Literal["unit", "raw"]


def _box(bank: ParameterBank, space: str) -> tuple[np.ndarray, np.ndarray]:
    """Bounds of pymoo's variables, after checking that the bank has them."""
    if space not in ("unit", "raw"):
        raise ValueError(f"space must be 'unit' or 'raw', got {space!r}.")
    if bank.dim == 0:
        raise ValueError("The bank has no sampled parameters to optimize.")
    if space == "unit":
        bank.from_unit(np.zeros(bank.dim))  # raises if a bound is missing
        return np.zeros(bank.dim), np.ones(bank.dim)
    low, high = bank.lower_bounds, bank.upper_bounds
    finite = np.isfinite(low) & np.isfinite(high)
    if not finite.all():
        names = [n for n, ok in zip(bank.dim_names, finite, strict=True) if not ok]
        raise ValueError(f"pymoo needs finite bounds; give a range to {names}.")
    return low, high


class BankProblem(Problem):
    """A pymoo ``Problem`` over a bank's sampled parameters.

    Args:
        bank: The parameter bank. Every sampled parameter needs finite
            bounds (a range). Do not add or remove parameters or constraints
            after creating the problem.
        objective: The function to minimize. It gets a full ``ParameterSet``
            (fixed and derived values included) and returns ``n_obj``
            numbers. With ``vectorized=True`` it gets a ``DataFrame`` with
            one row per candidate and returns an ``(n, n_obj)`` array or
            ``DataFrame``. pymoo minimizes; negate what you want to maximize.
        n_obj: Number of objectives.
        space: ``"unit"`` (default) searches ``[0, 1]^dim``, where log-scale
            parameters are searched in ``log10``. ``"raw"`` searches the
            values directly and ignores ``scale``. Avoid it for parameters in
            small SI units: pymoo's default crossover leaves two parents
            alone when they differ by less than ``1e-14``.
        vectorized: Evaluate the whole population in one call.
        n_constr_from_bank: Pass the bank's constraints to pymoo (see the
            module docstring). If False they are ignored.
        **kwargs: Passed to ``pymoo.core.problem.Problem``, for example
            ``elementwise_runner`` to run in parallel or
            ``replace_nan_values_by`` for simulations that fail.
    """

    def __init__(
        self,
        bank: ParameterBank,
        objective: Callable[[Any], Any],
        n_obj: int,
        *,
        space: Space = "unit",
        vectorized: bool = False,
        n_constr_from_bank: bool = True,
        **kwargs: Any,
    ) -> None:
        if n_obj < 1:
            raise ValueError("n_obj must be at least 1.")
        xl, xu = _box(bank, space)
        self.bank = bank
        self.objective = objective
        self.space = space
        super().__init__(
            n_var=bank.dim,
            n_obj=n_obj,
            n_ieq_constr=len(bank.constraints) if n_constr_from_bank else 0,
            xl=xl,
            xu=xu,
            elementwise=not vectorized,
            **kwargs,
        )

    def to_values(self, x: Any) -> np.ndarray:
        """Sampled values for pymoo variables ``x`` (one row or many).

        Int and bool dimensions are rounded, so these are the values the
        objective is evaluated at.

        Raises:
            ValueError: If a variable is outside the problem's bounds, for
                example because it belongs to a problem with another
                ``space``. Rounding errors at a bound are corrected.
        """
        x = np.asarray(x, dtype=float)
        slack = 1e-9 * (self.xu - self.xl)
        inside = (x >= self.xl - slack) & (x <= self.xu + slack)  # False for NaN
        if not inside.all():
            bad = ~np.atleast_2d(inside).all(axis=0)
            names = [n for n, b in zip(self.bank.dim_names, bad, strict=True) if b]
            raise ValueError(
                f"Variables outside the bounds of this space={self.space!r} "
                f"problem: {names}. To start from a design, use "
                "initial_population(problem, n) with this same problem."
            )
        x = np.clip(x, self.xl, self.xu)
        if self.space == "unit":
            return self.bank.from_unit(x)
        return np.asarray(np.where(self.bank.integer_mask, np.round(x), x))

    def _evaluate(
        self, x: np.ndarray, out: dict[str, Any], *args: Any, **kwargs: Any
    ) -> None:
        values = self.to_values(x)
        candidates: Any
        if self.elementwise:
            candidates = self.bank.array_to_instance(values)
            expected: tuple[int, ...] = (self.n_obj,)
        else:
            candidates = self.bank.array_to_dataframe(values)
            expected = (len(values), self.n_obj)
        if self.n_ieq_constr:
            # Before the objective runs, in case it edits its input.
            out["G"] = self.bank.constraint_violations(candidates)
        f = np.asarray(self.objective(candidates), dtype=float)
        if self.n_obj == 1 and f.shape == expected[:-1]:
            f = f[..., None]
        if f.shape != expected:
            raise ValueError(
                f"The objective returned shape {f.shape}; expected {expected} "
                f"for n_obj={self.n_obj}."
            )
        out["F"] = f


class IntegerRepair(Repair):
    """Round int and bool parameters in the population of a :class:`BankProblem`.

    Pass it to the algorithm, as in ``NSGA2(repair=IntegerRepair())``. It
    only moves integer variables onto the value that would be evaluated
    anyway, so pymoo can recognize and drop duplicate candidates.
    """

    def _do(self, problem: Any, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        if not isinstance(problem, BankProblem):
            raise TypeError("IntegerRepair only works with a BankProblem.")
        bank = problem.bank
        rounded = problem.to_values(X)
        if problem.space == "unit":
            rounded = bank.to_unit(rounded)
        return np.where(bank.integer_mask, rounded, X)


def initial_population(
    bank: ParameterBank | BankProblem,
    n: int,
    method: Literal["sobol", "lhs", "halton"] = "sobol",
    *,
    seed: SeedLike = None,
    rng: SeedLike = None,
) -> Population:
    """A space-filling first generation from :meth:`ParameterBank.design`.

    The points follow the bank's priors and satisfy its constraints. If the
    constraints remove some design points, random draws from
    :meth:`ParameterBank.sample` replace them.

    Args:
        bank: The :class:`BankProblem` the population is for, or just its
            bank if the problem uses the default ``space="unit"``.
        n: Population size. It need not be a power of two.
        method: ``"sobol"``, ``"lhs"`` or ``"halton"``.
        seed: Seed for reproducible points.
        rng: A ``numpy.random.Generator`` to draw from instead.

    Returns:
        A pymoo ``Population`` of exactly ``n`` individuals, to pass as an
        algorithm's ``sampling``.

    Raises:
        ConstraintSamplingError: If the constraints reject too many draws.
    """
    space = "unit"
    if isinstance(bank, BankProblem):
        space = bank.space
        bank = bank.bank
    _box(bank, space)
    if method not in ("sobol", "lhs", "halton"):
        raise ValueError(f"method must be 'sobol', 'lhs' or 'halton', got {method!r}.")
    generator = resolve_rng(seed, rng)
    # Sobol sequences are balanced at powers of two, so draw up to the next one.
    m = 2 ** math.ceil(math.log2(n)) if method == "sobol" and n > 0 else n
    values = bank.to_array(bank.design(m, method=method, rng=generator))[:n]
    if len(values) < n:
        extra = bank.to_array(bank.sample(n - len(values), rng=generator))
        values = np.vstack([values, extra])
    X = np.clip(bank.to_unit(values), 0.0, 1.0) if space == "unit" else values
    return Population.new(X=X)


def result_to_dataframe(
    bank: ParameterBank, res: Any, objective_names: Sequence[str] | None = None
) -> pd.DataFrame:
    """The solutions of a pymoo run as a ``DataFrame``.

    Args:
        bank: The bank the problem was built from, or a copy of it.
        res: What ``pymoo.optimize.minimize`` returned for a
            :class:`BankProblem`.
        objective_names: Column names for the objectives. Defaults to
            ``F0``, ``F1``, ...

    Returns:
        One row per solution in ``res.X``: the Pareto set, or the single best
        solution when ``n_obj`` is 1. The columns are all the bank's
        parameters (fixed and derived included), then the objectives. It has
        no rows if pymoo found no feasible solution. With pymoo's
        ``return_least_infeasible=True`` it then has the least bad one, which
        breaks a constraint; check with ``bank.is_feasible(df)``.
    """
    problem = res.problem
    if not isinstance(problem, BankProblem):
        raise TypeError("res must come from a run on a BankProblem.")
    if bank.dim_names != problem.bank.dim_names:
        raise ValueError(
            f"The bank's sampled parameters {bank.dim_names} differ from the "
            f"problem's {problem.bank.dim_names}."
        )
    if objective_names is None:
        names = [f"F{i}" for i in range(problem.n_obj)]
    else:
        names = list(objective_names)
    if len(names) != problem.n_obj:
        raise ValueError(
            f"objective_names has {len(names)} name(s); the problem has "
            f"{problem.n_obj} objective(s)."
        )
    clash = sorted(set(names) & set(bank.names))
    if clash:
        raise ValueError(f"Objective names {clash} are also parameter names.")
    X = np.empty((0, bank.dim)) if res.X is None else np.atleast_2d(res.X)
    F = np.empty((0, problem.n_obj)) if res.F is None else np.atleast_2d(res.F)
    df = bank.array_to_dataframe(problem.to_values(X))
    return pd.concat([df, pd.DataFrame(F, columns=names)], axis=1)


__all__ = [
    "BankProblem",
    "IntegerRepair",
    "initial_population",
    "result_to_dataframe",
]
