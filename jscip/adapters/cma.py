"""CMA-ES (``pycma``) adapter: fit a bank's sampled parameters.

Needs the ``cma`` extra. Three entry points, from least to most
automatic:

* :func:`cma_options` describes a bank to pycma (start, step size, bounds,
  integer variables) for code that calls ``cma`` itself;
* :class:`BankCMA` is an ask/tell loop for simulations run in parallel batches;
* :func:`minimize` runs the whole optimization of a Python function.

Search coordinates
------------------
pycma works best when every variable has a similar scale, so it never sees
parameter values. Each sampled dimension gets a search coordinate:

* float parameters use the unit coordinate of
  :meth:`~jscip.ParameterBank.to_unit` (log10 for ``scale="log"``), bounded by
  [0, 1];
* int and bool parameters use their own value. pycma's
  ``integer_variables`` rounds in search coordinates, so on [0, 1] only the two
  end values could ever be reached. ``CMA_stds`` rescales the step size so that
  ``sigma0`` is still a fraction of the range.

:meth:`CMASetup.encode` and :meth:`CMASetup.decode` convert between search
coordinates and sampled values.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from .._install import install_hint
from .._rng import SeedLike, resolve_rng
from ..bank import ParameterBank
from ..constraints import as_constraint
from ..parameter_set import ParameterSet

__all__ = ["BankCMA", "CMAResult", "CMASetup", "cma_options", "minimize"]

ConstraintMode = Literal["penalty", "cma_constrained"]
ConstraintFn = Callable[[ParameterSet], Sequence[float] | np.ndarray]
Start = Literal["default", "center"] | ParameterSet | np.ndarray

#: pycma options that cma_options, or the seed argument, already decides.
_OWNED_OPTIONS = {
    "bounds",
    "integer_variables",
    "CMA_stds",
    "seed",
    "randn",
    "fixed_variables",
    "scaling_of_variables",
    "transformation",
    "typical_x",
}
_HISTORY_COLUMNS = ("iteration", "objective", "feasible")
#: pycma's default tolerances, made relative to the objective's own scale.
_RELATIVE_TOLERANCES = {"tolfun": 1e-11, "tolfunhist": 1e-12}
#: Batches' worth of real (not penalty) values used to measure that scale.
_SCALE_BATCHES = 10
#: Values this many times further from the best than the next one are penalties.
_PENALTY_GAP = 1e6
#: Draws when looking for a feasible point. Row-by-row Python constraints are far
#: slower to check than vectorized ones.
_FEASIBLE_DRAWS = 100_000
_FEASIBLE_DRAWS_SLOW = 10_000
#: Stands in for "worst value so far" until a set has been evaluated.
_NO_VALUE_YET = 1e10


def _randn(*shape: int) -> Any:
    """``np.random.randn``, always on the global state.

    The original is a bound method, and unpickling it makes a separate copy of
    the global state, which :meth:`BankCMA._private_random_state` can't reach.
    """
    return np.random.randn(*shape)


def _import_cma() -> Any:
    try:
        with warnings.catch_warnings():
            # pycma warns on import when matplotlib, which it only plots with,
            # is missing.
            warnings.filterwarnings("ignore", message="Could not import matplotlib")
            import cma  # type: ignore[import-not-found, import-untyped, unused-ignore]
    except ImportError as e:
        raise ImportError(
            "The CMA-ES adapter needs the 'cma' package. Install it with: "
            + install_hint("cma")
        ) from e
    return cma


@dataclass(frozen=True)
class CMASetup:
    """What pycma needs to know about a bank; see :func:`cma_options`.

    Attributes:
        x0: Start point in search coordinates.
        sigma0: Initial step size.
        options: The pycma options ``bounds``, ``integer_variables`` and
            ``CMA_stds``.
    """

    x0: np.ndarray
    sigma0: float
    options: dict[str, Any]
    _bank: ParameterBank
    _offset: np.ndarray
    _width: np.ndarray

    def encode(self, x: Any) -> np.ndarray:
        """Search coordinates of sampled values.

        Args:
            x: Anything :meth:`~jscip.ParameterBank.to_array` accepts.
        """
        return np.asarray(self._offset + self._bank.to_unit(x) * self._width)

    def decode(self, z: Any) -> np.ndarray:
        """Sampled values, inside their ranges, of search coordinates.

        Args:
            z: Array of shape ``(dim,)`` or ``(n, dim)``.
        """
        u = (np.asarray(z, dtype=float) - self._offset) / self._width
        return self._bank.from_unit(np.clip(u, 0.0, 1.0))


def cma_options(
    bank: ParameterBank,
    *,
    space: Literal["unit"] = "unit",
    sigma0: float = 0.25,
    x0: Start = "default",
) -> CMASetup:
    """Describe a bank's sampled parameters to pycma.

    Does not import ``cma``. Use the result with any pycma function::

        setup = cma_options(bank)
        x, es = cma.fmin2(
            lambda z: loss(bank.array_to_instance(setup.decode(z))),
            setup.x0, setup.sigma0, setup.options,
        )

    Args:
        bank: The bank. Every sampled parameter needs a finite range.
        space: Search coordinates. Only ``"unit"`` is available; see the
            module docstring for what it means for int and bool parameters.
        sigma0: Initial step size, as a fraction of each parameter's range
            (of its log10 range for ``scale="log"``).
        x0: Where to start: ``"default"`` (each parameter's ``value``),
            ``"center"`` (the middle of the box), or one parameter set, for
            example a row of a design, as a ``ParameterSet`` or an array of
            sampled values.

    Raises:
        ValueError: If nothing is sampled, a range is missing, or ``x0`` is
            outside the ranges.
    """
    if space != "unit":
        raise ValueError(f"space must be 'unit', got {space!r}.")
    if not (np.isfinite(sigma0) and sigma0 > 0):
        raise ValueError(f"sigma0 must be a positive number, got {sigma0!r}.")
    if bank.dim == 0:
        raise ValueError("The bank has no sampled parameters to optimize.")

    low, high = bank.lower_bounds, bank.upper_bounds
    stepped = bank.integer_mask & (high > low)
    offset = np.where(stepped, low, 0.0)
    width = np.ones(bank.dim)
    width[stepped] = (high - low)[stepped]
    # Half a step of margin, so that rounding gives the end values the same
    # share of the search space as every other integer.
    margin = np.where(stepped, 0.5, 0.0)

    if isinstance(x0, str):
        if x0 == "default":
            start = bank.get_default_values(return_array=True)
        elif x0 == "center":
            start = bank.from_unit(np.full(bank.dim, 0.5))
        else:
            raise ValueError(
                f"x0 must be 'default', 'center' or a parameter set, got {x0!r}."
            )
    else:
        start = bank.to_array(x0)
    if start.ndim != 1:
        raise ValueError(f"x0 must be one parameter set, got shape {start.shape}.")
    u0 = bank.to_unit(start)
    outside = ~((u0 >= -1e-9) & (u0 <= 1 + 1e-9))
    if outside.any():
        names = [n for n, o in zip(bank.dim_names, outside, strict=True) if o]
        raise ValueError(f"x0 is outside the range of {names}.")

    return CMASetup(
        x0=offset + np.clip(u0, 0.0, 1.0) * width,
        sigma0=float(sigma0),
        options={
            "bounds": [(offset - margin).tolist(), (offset + width + margin).tolist()],
            "integer_variables": np.flatnonzero(stepped).tolist(),
            "CMA_stds": width.tolist(),
        },
        _bank=bank,
        _offset=offset,
        _width=width,
    )


@dataclass(frozen=True)
class CMAResult:
    """The outcome of a CMA-ES run.

    Attributes:
        best: The feasible parameter set with the lowest objective, or None if
            no feasible set was evaluated successfully.
        value: Its objective (NaN if there is none).
        history: One row per candidate, in order: the bank's parameters, then
            ``iteration``, ``objective`` (NaN if not evaluated or failed) and
            ``feasible`` (satisfies the bank's constraints).
        evaluations: Number of objective values computed.
        stop: pycma's termination conditions, such as ``{"maxfevals": 1500}``.
    """

    best: ParameterSet | None
    value: float
    history: pd.DataFrame
    evaluations: int
    stop: dict[str, Any]


class BankCMA:
    """Ask/tell CMA-ES over a bank, for simulations run in batches.

    Example::

        opt = BankCMA(bank, seed=0, popsize=32, maxfevals=5000)
        while not opt.stop():
            batch = opt.ask()               # DataFrame, one row per simulation
            opt.tell(run_parallel(batch))   # one value per row, lower is better
        print(opt.result().best)

    An instance can be pickled between ``ask`` and ``tell`` to resume a long
    run, if the bank can (constraints written as expression strings can).

    Args:
        bank: The bank. Every sampled parameter needs a finite range.
        sigma0: Initial step size as a fraction of each range.
        x0: Start point; see :func:`cma_options`.
        seed: Int, ``SeedSequence`` or ``Generator``. NumPy's global random
            state is neither used nor changed.
        constraints: How to handle the bank's constraints.

            * ``"penalty"``: :meth:`ask` leaves infeasible candidates out, so
              they are never simulated, and CMA-ES ranks them behind every
              feasible one, closest to the feasible region first.
            * ``"cma_constrained"``: every candidate is returned and must be
              simulated; pycma's augmented Lagrangian
              (``ConstrainedFitnessAL``, as in ``cma.fmin_con2``) sets the
              penalty. Give it ``constraint_fn`` too when there is more than
              one constraint.

        constraint_fn: For ``"cma_constrained"``: takes a ``ParameterSet`` and
            returns one number per constraint, at most 0 when satisfied and
            growing with the violation, such as
            ``[math.log10(ps["ratio"] / 10)]`` for ``ratio <= 10``. Without it
            pycma only learns whether each of the bank's constraints holds,
            not by how much, and may fail to find a good feasible set. A set
            counts as feasible if it passes both this and the bank.
        **opts: pycma options, such as ``popsize``, ``maxfevals``,
            ``maxiter``, ``ftarget`` or ``tolfun`` (see ``cma.CMAOptions()``).
            ``maxfevals`` counts all candidates, also those left out.
            ``tolfun`` and ``tolfunhist`` are absolute if given; by default
            they are 1e-11 and 1e-12 times the spread of the best early
            objective values, so that the units do not matter.

    Raises:
        ValueError: If fewer than two dimensions are sampled, or with
            ``"penalty"`` if no feasible set can be found to steer toward.
    """

    def __init__(
        self,
        bank: ParameterBank,
        *,
        sigma0: float = 0.25,
        x0: Start = "default",
        seed: SeedLike = None,
        constraints: ConstraintMode = "penalty",
        constraint_fn: ConstraintFn | None = None,
        **opts: Any,
    ) -> None:
        if constraints not in ("penalty", "cma_constrained"):
            raise ValueError(
                "constraints must be 'penalty' or 'cma_constrained', "
                f"got {constraints!r}."
            )
        if constraint_fn is not None and constraints != "cma_constrained":
            raise ValueError("constraint_fn needs constraints='cma_constrained'.")
        owned = sorted(_OWNED_OPTIONS & set(opts))
        if owned:
            raise TypeError(
                f"pycma option(s) {owned} are set by the adapter; change the "
                "bank, x0, sigma0 or seed instead."
            )
        clash = sorted(set(_HISTORY_COLUMNS) & set(bank.names))
        if clash:
            raise ValueError(f"Parameter name(s) {clash} are history column names.")
        if bank.dim == 1:
            raise ValueError(
                "CMA-ES needs at least two sampled dimensions. For one, use "
                "scipy.optimize.minimize_scalar."
            )
        cma = _import_cma()

        self.bank = bank
        self.setup = cma_options(bank, sigma0=sigma0, x0=x0)
        rng = resolve_rng(seed)
        self._random_state = np.random.RandomState(int(rng.integers(2**32))).get_state()
        self._constraint_fn = constraint_fn
        self._lagrangian: Any = None
        self._ftarget: float | None = None
        if constraints == "cma_constrained" and (bank.constraints or constraint_fn):
            self._lagrangian = cma.ConstrainedFitnessAL(
                None, None, dimension=bank.dim, logging=0, archives=False
            )
            opts.setdefault("tolstagnation", 0)  # as cma.fmin_con2 does
            # pycma would compare ftarget with the penalized objective, which
            # infeasible sets can push below it; stop() checks it instead.
            ftarget = opts.pop("ftarget", None)
            self._ftarget = None if ftarget is None else float(ftarget)
            if constraint_fn is None:
                warnings.warn(
                    "constraints='cma_constrained' only learns whether each "
                    "constraint holds, and may miss the best feasible set. Pass "
                    "constraint_fn to say by how much, or use 'penalty'.",
                    UserWarning,
                    stacklevel=2,
                )
        # Off until the objective's scale is known.
        self._relative = [k for k in _RELATIVE_TOLERANCES if k not in opts]
        self._values = np.empty(0)  # every finite objective so far
        options = {
            "verbose": -9,
            "verb_disp": 0,
            "verb_log": 0,  # no outcmaes/ files
            **dict.fromkeys(self._relative, 0),
            **opts,
            **self.setup.options,
            "randn": _randn,
            "seed": np.nan,  # leave seeding to _private_random_state
        }
        with self._private_random_state():
            self._es = cma.CMAEvolutionStrategy(
                self.setup.x0, self.setup.sigma0, options
            )

        self._anchor = self._feasible_point(rng)
        self._best_x: np.ndarray | None = None
        self._best_value = np.inf
        self._worst_value = -np.inf
        self._evaluations = 0
        self._iteration = 0
        self._z: list[np.ndarray] | None = None  # the batch waiting for tell()
        self._x = np.empty((0, bank.dim))
        self._satisfied = np.empty((0, len(bank.constraints)), dtype=bool)
        self._margins = np.empty((0, 0))
        self._xs: list[np.ndarray] = []
        self._records: list[pd.DataFrame] = []

    @contextmanager
    def _private_random_state(self) -> Iterator[None]:
        """Run pycma on this run's own random state.

        pycma's integer handling draws from NumPy's global state even when it
        is given another generator, so the state is swapped instead.
        """
        outside = np.random.get_state()
        np.random.set_state(self._random_state)
        try:
            yield
        finally:
            self._random_state = np.random.get_state()
            np.random.set_state(outside)

    def _feasible_point(self, rng: np.random.Generator) -> np.ndarray | None:
        """A feasible point in unit coordinates to pull infeasible sets toward."""
        x0 = self.setup.decode(self.setup.x0)
        if self.bank.is_feasible(x0):
            return self.bank.to_unit(x0)
        if self._lagrangian is not None:
            return None  # pycma steers by the constraints themselves
        # Draw from the whole box, as CMA-ES does: a narrow prior could miss the
        # feasible region.
        fast = all(as_constraint(c).vectorized for c in self.bank.constraints)
        budget = _FEASIBLE_DRAWS if fast else _FEASIBLE_DRAWS_SLOW
        budget = max(budget, self.bank.max_attempts)
        drawn = 0
        while drawn < budget:
            n = min(1_000 + 9 * drawn, _FEASIBLE_DRAWS, budget - drawn)
            x = self.bank.from_unit(rng.random((n, self.bank.dim)))
            feasible = self.bank.is_feasible(x)
            if feasible.any():
                return self.bank.to_unit(x[np.argmax(feasible)])
            drawn += n
        raise ValueError(
            f"x0 breaks the constraints, and none of {drawn} random draws "
            "satisfies them. Pass a feasible x0, relax the constraints, or raise "
            "the bank's max_attempts."
        )

    @property
    def es(self) -> Any:
        """The underlying ``cma.CMAEvolutionStrategy``."""
        return self._es

    @property
    def _asked(self) -> np.ndarray:
        """Which candidates of the current batch ask() returned."""
        if self._lagrangian is not None:
            return np.ones(len(self._x), dtype=bool)
        return np.asarray(self._satisfied.all(axis=1))

    def ask(self) -> pd.DataFrame:
        """The next batch of full parameter sets to evaluate.

        With ``constraints="penalty"`` the batch holds only feasible sets, so
        it may be shorter than ``popsize``, or empty. Pass its values, even if
        there are none, to :meth:`tell`.
        """
        if self._z is not None:
            raise RuntimeError("Call tell() with the last batch before ask().")
        with self._private_random_state():
            z = self._es.ask()
        self._x = self.setup.decode(np.asarray(z))
        self._satisfied = self.bank.evaluate_constraints(self._x)
        # pycma expects positive numbers for broken constraints.
        self._margins = np.where(self._satisfied, -1.0, 1.0)
        if self._constraint_fn is not None:
            sets = [self.bank.array_to_instance(x) for x in self._x]
            self._margins = np.array(
                [np.atleast_1d(self._constraint_fn(ps)) for ps in sets], dtype=float
            )
            self._satisfied = np.hstack([self._satisfied, self._margins <= 0])
        self._z = z
        return self.bank.array_to_dataframe(self._x[self._asked])

    def tell(self, values: Sequence[float] | np.ndarray | pd.Series) -> None:
        """Report the objective of each row of the last :meth:`ask`.

        Args:
            values: One number per row, lower is better, in row order. A
                ``Series`` is matched by index instead. NaN or infinite values
                mark failed simulations, which are ranked last.
        """
        if self._z is None:
            raise RuntimeError("Call ask() before tell().")
        asked = self._asked
        n = int(asked.sum())
        if isinstance(values, pd.Series):
            if sorted(values.index) != list(range(n)):
                raise ValueError("The Series index must match the rows of ask().")
            values = values.sort_index()
        told = np.asarray(values, dtype=float)
        if told.shape != (n,):
            raise ValueError(f"Expected {n} values, got shape {told.shape}.")

        objective = np.full(len(self._x), np.nan)
        objective[asked] = np.where(np.isfinite(told), told, np.nan)
        feasible = np.asarray(self._satisfied.all(axis=1))
        self._update_best(objective, feasible)
        self._update_tolerances(objective)
        fitness = self._fitness(objective)
        with self._private_random_state(), warnings.catch_warnings():
            if self._constraint_fn is None:
                # __init__ has warned about yes/no constraints in plainer words.
                warnings.filterwarnings("ignore", message=r"iqr\(f\)")
            self._es.tell(self._z, fitness.tolist())
            if self._lagrangian is not None:
                self._lagrangian.update(self._es)

        self._xs.append(self._x)
        self._records.append(
            pd.DataFrame(
                {
                    "iteration": self._iteration,
                    "objective": objective,
                    "feasible": feasible,
                }
            )
        )
        self._evaluations += n
        self._iteration += 1
        self._z = None

    def _update_tolerances(self, objective: np.ndarray) -> None:
        """Scale pycma's absolute tolerances to the objective's units.

        The scale is the spread of the best values among the early ones.
        Simulators often return a huge number such as 1e9 for a failed run.
        Such penalties are left out: a converging run fills every distance from
        the best value, so a wide gap there separates them from real values.
        """
        if not self._relative:
            return
        finite = objective[np.isfinite(objective)]
        self._values = np.concatenate([self._values, finite])
        if not len(self._values):
            return
        popsize = self._es.popsize
        with np.errstate(over="ignore"):
            distance = self._values - self._values.min()
            ranked = np.sort(distance)
            gap = (ranked[:-1] > 0) & (ranked[1:] / _PENALTY_GAP > ranked[:-1])
            real = (
                distance[distance <= ranked[np.argmax(gap)]] if gap.any() else distance
            )
            early = np.sort(real[: _SCALE_BATCHES * popsize])
            # Zero turns the tolerances off while there is too little to go on.
            scale = float(early[:popsize][-1] - early[0]) if len(real) >= 3 else 0.0
        if not np.isfinite(scale):
            scale = 0.0
        for name in self._relative:
            self._es.opts[name] = _RELATIVE_TOLERANCES[name] * scale

    def _update_best(self, objective: np.ndarray, feasible: np.ndarray) -> None:
        ok = np.isfinite(objective)
        if ok.any():
            self._worst_value = max(self._worst_value, float(objective[ok].max()))
        score = np.where(ok & feasible, objective, np.inf)
        i = int(np.argmin(score))
        if score[i] < self._best_value:
            self._best_value = float(score[i])
            self._best_x = self._x[i]
            self._anchor = self.bank.to_unit(self._x[i])

    def _fitness(self, objective: np.ndarray) -> np.ndarray:
        """What CMA-ES minimizes: the objective, with bad candidates last."""
        ok = np.isfinite(objective) & np.isfinite(self._margins).all(axis=1)
        fitness = objective.copy()
        if self._lagrangian is not None and ok.any():
            # ConstrainedFitnessAL calls both functions once per candidate.
            for i in np.flatnonzero(ok):
                self._lagrangian.fun = lambda _, i=i: float(objective[i])
                self._lagrangian.constraints = lambda _, i=i: self._margins[i]
                fitness[i] = self._lagrangian(self._x[i])
            # Closures cannot be pickled.
            self._lagrangian.fun = self._lagrangian.constraints = None
        if ok.all():
            return fitness

        if np.isfinite(self._worst_value):
            worst = max(self._worst_value, float(fitness[ok].max(initial=-np.inf)))
            best = min(self._best_value, float(fitness[ok].min(initial=np.inf)))
            spread = worst - best if np.isfinite(best) else 0.0
            step = max(spread, 1e-6 * abs(worst)) or 1.0
        else:
            worst, step = _NO_VALUE_YET, 1.0
        # Fewer broken constraints first, then closer to a feasible point.
        order = np.sum(~self._satisfied, axis=1).astype(float)
        if self._anchor is not None:
            distance = np.linalg.norm(self.bank.to_unit(self._x) - self._anchor, axis=1)
            order += distance / (1.0 + distance)
        return np.where(ok, fitness, worst + step * (1.0 + order))

    def stop(self) -> dict[str, Any]:
        """pycma's termination conditions; empty (false) while running."""
        conditions = dict(self._es.stop())
        if self._ftarget is not None and self._best_value <= self._ftarget:
            conditions["ftarget"] = self._ftarget
        return conditions

    def result(self) -> CMAResult:
        """The best set and the history so far."""
        x = np.concatenate([np.empty((0, self.bank.dim)), *self._xs])
        history = self.bank.array_to_dataframe(x)
        if self._records:
            history = pd.concat(
                [history, pd.concat(self._records, ignore_index=True)], axis=1
            )
        else:
            history = history.reindex(columns=[*history.columns, *_HISTORY_COLUMNS])
        x_best = self._best_x
        return CMAResult(
            best=None if x_best is None else self.bank.array_to_instance(x_best),
            value=float("nan") if x_best is None else self._best_value,
            history=history,
            evaluations=self._evaluations,
            stop=self.stop(),
        )


def minimize(
    bank: ParameterBank,
    fn: Callable[[ParameterSet], float],
    *,
    sigma0: float = 0.25,
    x0: Start = "default",
    seed: SeedLike = None,
    constraints: ConstraintMode = "penalty",
    constraint_fn: ConstraintFn | None = None,
    **opts: Any,
) -> CMAResult:
    """Minimize ``fn`` over a bank's sampled parameters with CMA-ES.

    Candidates are evaluated one at a time; use :class:`BankCMA` to run them in
    parallel. The arguments are those of :class:`BankCMA`.

    Args:
        bank: The bank. Every sampled parameter needs a finite range.
        fn: Takes a full ``ParameterSet`` (fixed and derived values included)
            and returns the number to minimize. Return NaN for a failed
            simulation.
        sigma0: Initial step size as a fraction of each range.
        x0: ``"default"``, ``"center"`` or a parameter set.
        seed: Makes the run reproducible.
        constraints: ``"penalty"`` or ``"cma_constrained"``.
        constraint_fn: Constraint margins for ``"cma_constrained"``.
        **opts: pycma options, such as ``maxfevals`` or ``ftarget``.

    Returns:
        The best parameter set, its value and the history as a ``DataFrame``.
    """
    opt = BankCMA(
        bank,
        sigma0=sigma0,
        x0=x0,
        seed=seed,
        constraints=constraints,
        constraint_fn=constraint_fn,
        **opts,
    )
    while not opt.stop():
        opt.ask()
        rows = opt._x[opt._asked]
        opt.tell([float(fn(bank.array_to_instance(x))) for x in rows])
    return opt.result()
