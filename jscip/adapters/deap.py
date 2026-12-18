"""Run DEAP genetic algorithms on a :class:`~jscip.ParameterBank`.

Needs the ``deap`` extra. :func:`register_bank` sets up a DEAP
toolbox; :func:`individual_to_instance` and :func:`hof_to_dataframe` turn
individuals back into parameter sets.

An individual is a plain list of floats with one entry per
``bank.dim_names``, in one of two spaces:

* ``"unit"`` (default): positions in ``[0, 1]`` from
  :meth:`~jscip.ParameterBank.to_unit`, linear in ``log10`` for
  ``scale="log"`` parameters.
* ``"raw"``: the parameter values themselves.

Prefer ``"unit"``. In raw space a step is as large at the bottom of a
conductance's range as at the top, and DEAP's crossover leaves two values
alone when they differ by less than 1e-14, which is a real difference for SI
conductances and capacitances near 1e-12.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from .._install import install_hint
from ..bank import ParameterBank
from ..parameter_set import ParameterSet

try:
    from deap import base, tools
except ImportError as e:
    raise ImportError(
        "jscip.adapters.deap needs DEAP. Install it with: " + install_hint("deap")
    ) from e

Space = Literal["unit", "raw"]


class BankFitness(base.Fitness):  # type: ignore[misc]
    """A DEAP fitness whose weights are set per instance.

    DEAP normally creates one class per set of weights at run time
    (``deap.creator``). A regular class can be pickled for parallel runs
    without further setup.
    """

    def __init__(self, weights: Sequence[float], values: Sequence[float] = ()) -> None:
        self.weights = tuple(weights)
        super().__init__(values)

    def __deepcopy__(self, memo: dict[int, Any]) -> BankFitness:
        new = type(self)(self.weights)
        new.wvalues = self.wvalues
        return new


class BankIndividual(list[float]):
    """A list of floats with a :class:`BankFitness`."""

    def __init__(self, values: Iterable[float], weights: Sequence[float]) -> None:
        super().__init__(values)
        self.fitness = BankFitness(weights)


def search_box(
    bank: ParameterBank, space: Space = "unit"
) -> tuple[list[float], list[float]]:
    """Lower and upper bound of each gene, as lists (DEAP rejects arrays).

    Raises:
        ValueError: If ``space`` is unknown, or the bank has no sampled
            parameters or a sampled dimension without usable bounds.
    """
    if space not in ("unit", "raw"):
        raise ValueError(f"space must be 'unit' or 'raw', got {space!r}.")
    if bank.dim == 0:
        raise ValueError("The bank has no sampled parameters to optimize.")
    if space == "unit":
        bank.from_unit(np.zeros(bank.dim))  # raises without finite bounds
        return [0.0] * bank.dim, [1.0] * bank.dim
    low, high = bank.lower_bounds, bank.upper_bounds
    bad = ~(np.isfinite(low) & np.isfinite(high) & (low < high))
    if bad.any():
        names = [n for n, b in zip(bank.dim_names, bad, strict=True) if b]
        raise ValueError(
            f"Raw individuals need finite bounds with low < high; "
            f"give a range to {names}."
        )
    return low.tolist(), high.tolist()


def _decode(bank: ParameterBank, individuals: Any, space: Space) -> np.ndarray:
    """Sampled values, shape ``(n, dim)``, of a sequence of individuals."""
    bounds = search_box(bank, space)
    low, high = np.array(bounds[0]), np.array(bounds[1])
    genes = np.array([list(ind) for ind in individuals], dtype=float)
    if len(genes) == 0:
        genes = genes.reshape(0, bank.dim)
    if genes.ndim != 2 or genes.shape[1] != bank.dim:
        raise ValueError(
            f"Individuals have shape {genes.shape[1:]}; expected width "
            f"{bank.dim} ({bank.dim_names})."
        )
    # Written so that NaN counts as outside; the slack is for rounding only.
    slack = 1e-9 * (high - low)
    inside = (genes >= low - slack) & (genes <= high + slack)
    if not inside.all():
        row, col = np.argwhere(~inside)[0]
        raise ValueError(
            f"{bank.dim_names[col]!r} = {genes[row, col]} is outside its "
            f"{space}-space bounds [{low[col]}, {high[col]}]. Pass the space "
            "the individual was made in, and use bounded operators."
        )
    genes = np.clip(genes, low, high)
    return bank.from_unit(genes) if space == "unit" else genes


def individual_to_instance(
    bank: ParameterBank, ind: Sequence[float], *, space: Space = "unit"
) -> ParameterSet:
    """The full ``ParameterSet`` an individual stands for.

    Fixed values are filled in, derived values computed, and int and bool
    parameters rounded.

    Args:
        bank: The bank the individual was made from.
        ind: One value per ``bank.dim_names``.
        space: The space the individual is in. It must match the one given
            to :func:`register_bank` or ``BankEvaluator``.

    Raises:
        ValueError: If a value is NaN or outside its bounds.
    """
    return bank.array_to_instance(_decode(bank, [ind], space)[0])


def hof_to_dataframe(
    bank: ParameterBank,
    hall_of_fame: Iterable[Any],
    *,
    space: Space = "unit",
    objective_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """A ``DataFrame`` of the parameter sets in a hall of fame, in its order.

    Works for any iterable of individuals: a ``HallOfFame`` (best first), a
    ``ParetoFront`` or a population.

    Args:
        bank: The bank the individuals were made from.
        hall_of_fame: The individuals.
        space: The space the individuals are in.
        objective_names: Column names for the fitness values. Defaults to
            ``objective_0``, ``objective_1``, ...

    Returns:
        One row per individual: every bank parameter, then one column per
        objective if any individual has been evaluated (``NaN`` for those
        that have not).
    """
    individuals = list(hall_of_fame)
    df = bank.array_to_dataframe(_decode(bank, individuals, space))
    scores = [
        tuple(ind.fitness.values) if hasattr(ind, "fitness") else ()
        for ind in individuals
    ]
    k = max((len(s) for s in scores), default=0)
    if k == 0:
        return df
    names = [f"objective_{i}" for i in range(k)]
    if objective_names is not None:
        names = list(objective_names)
    if len(names) != k:
        raise ValueError(f"Got names {names} for {k} objective(s).")
    taken = [n for n in names if n in df.columns]
    if taken:
        raise ValueError(f"Objective names {taken} are already bank parameters.")
    for i, name in enumerate(names):
        df[name] = [s[i] if s else np.nan for s in scores]
    return df


def register_bank(
    toolbox: Any,
    bank: ParameterBank,
    *,
    space: Space = "unit",
    individual: Any = None,
    weights: Sequence[float] = (-1.0,),
    eta: float = 20.0,
    indpb: float | None = None,
) -> None:
    """Register a bank's individuals and bounded operators on a DEAP toolbox.

    Registers:

    * ``attributes()``: one list of genes drawn from the bank's prior,
      subject to its constraints;
    * ``individual()``: an individual made from ``attributes()``;
    * ``population(n, design=None)``: ``n`` individuals. With ``design`` set to
      ``"sobol"``, ``"lhs"`` or ``"halton"`` they come from
      :meth:`~jscip.ParameterBank.design`, and prior draws replace the
      points that break a constraint;
    * ``mate``: ``cxSimulatedBinaryBounded`` within the bank's bounds;
    * ``mutate``: ``mutPolynomialBounded`` within the bank's bounds.

    ``evaluate`` and ``select`` are left to you. All randomness follows
    Python's ``random`` module, as in DEAP itself, so ``random.seed(0)``
    makes a run reproducible.

    Args:
        toolbox: A ``deap.base.Toolbox``.
        bank: The bank to search. Every sampled parameter needs finite bounds.
        space: ``"unit"`` or ``"raw"``; see the module docstring.
        individual: Class to build individuals with, called with a list of
            floats (for example ``creator.Individual``). By default a list
            with a fitness that uses ``weights``.
        weights: Fitness weights of the default individual: one per
            objective, negative to minimize. Ignored with ``individual``.
        eta: Crowding degree of both operators. Larger values keep children
            closer to their parents.
        indpb: Probability of mutating each gene. Defaults to ``1 / bank.dim``.
    """
    low, high = search_box(bank, space)

    def make(genes: Iterable[float]) -> Any:
        if individual is not None:
            return individual(genes)
        return BankIndividual(genes, weights)

    def generator() -> np.random.Generator:
        return np.random.default_rng(random.getrandbits(64))

    def encode(sets: Any) -> list[list[float]]:
        x = bank.to_array(sets)
        genes = bank.to_unit(x) if space == "unit" else x
        rows: list[list[float]] = np.clip(genes, low, high).tolist()
        return rows

    def attributes() -> list[float]:
        return encode(bank.sample(1, rng=generator()))[0]

    def population(
        n: int, design: Literal["sobol", "lhs", "halton"] | None = None
    ) -> list[Any]:
        rng = generator()
        rows: list[list[float]] = []
        if design is not None:
            if design not in ("sobol", "lhs", "halton"):
                raise ValueError(
                    f"design must be 'sobol', 'lhs' or 'halton', got {design!r} "
                    "(the size of a grid is not n)."
                )
            rows = encode(bank.design(n, method=design, rng=rng))
        if len(rows) < n:
            rows += encode(bank.sample(n - len(rows), rng=rng))
        return [make(row) for row in rows]

    toolbox.register("attributes", attributes)
    toolbox.register("individual", tools.initIterate, make, attributes)
    toolbox.register("population", population)
    toolbox.register("mate", tools.cxSimulatedBinaryBounded, eta=eta, low=low, up=high)
    toolbox.register(
        "mutate",
        tools.mutPolynomialBounded,
        eta=eta,
        low=low,
        up=high,
        indpb=1.0 / bank.dim if indpb is None else indpb,
    )


__all__ = [
    "BankFitness",
    "BankIndividual",
    "hof_to_dataframe",
    "individual_to_instance",
    "register_bank",
    "search_box",
]
