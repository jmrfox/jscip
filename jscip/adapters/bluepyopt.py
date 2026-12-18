"""Optimize a :class:`~jscip.ParameterBank` with BluePyOpt.

Needs the ``bluepyopt`` extra. :class:`BankEvaluator` is a BluePyOpt
evaluator built from a bank and an objective function, for
``bluepyopt.deapext.optimisations.IBEADEAPOptimisation`` and
``DEAPOptimisation``. NEURON is not needed.

:func:`~jscip.adapters.deap.individual_to_instance` and
:func:`~jscip.adapters.deap.hof_to_dataframe`, which read the results, are
also importable from here. See :mod:`jscip.adapters.deap` for the two spaces.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .._install import install_hint
from ..bank import ParameterBank
from ..parameter_set import ParameterSet

try:
    from bluepyopt.evaluators import Evaluator
    from bluepyopt.objectives import Objective
    from bluepyopt.parameters import Parameter
except ImportError as e:
    raise ImportError(
        "jscip.adapters.bluepyopt needs BluePyOpt. Install it with: "
        + install_hint("bluepyopt")
    ) from e

from .deap import Space, hof_to_dataframe, individual_to_instance, search_box

ObjectiveFn = Callable[[ParameterSet], "float | Sequence[float] | Mapping[str, float]"]


class BankEvaluator(Evaluator):  # type: ignore[misc]
    """A BluePyOpt evaluator for a parameter bank. All objectives are minimized.

    Args:
        bank: The bank to search. Every sampled parameter needs finite bounds.
        objective_fn: Called with a full ``ParameterSet``. Returns one value
            per objective: a sequence in the order of ``objective_names``, a
            mapping by objective name (extra keys are ignored), or a plain
            number for a single objective.
        objective_names: Name of each objective.
        space: What the optimizer sees. ``"unit"`` (default) is ``[0, 1]`` per
            dimension, with log-scale parameters linear in ``log10``;
            ``"raw"`` is the values and bounds themselves.
        penalty: Value given to every objective of an individual that breaks
            a constraint, without calling ``objective_fn``, and to any single
            objective that comes back ``NaN`` or infinite. It must be above
            the worst real score; a ``RuntimeWarning`` says when it is not.

    Attributes:
        params: One ``bluepyopt.parameters.Parameter`` per ``bank.dim_names``.
        objectives: One ``bluepyopt.objectives.Objective`` per objective.
        param_names: Names of ``params``.
        objective_names: Names of ``objectives``.
    """

    def __init__(
        self,
        bank: ParameterBank,
        objective_fn: ObjectiveFn,
        objective_names: Sequence[str],
        *,
        space: Space = "unit",
        penalty: float = 1e9,
    ) -> None:
        names = list(objective_names)
        if (
            isinstance(objective_names, str)
            or not names
            or len(set(names)) < len(names)
        ):
            raise ValueError(
                "objective_names must be a non-empty list of distinct names, "
                f"got {objective_names!r}."
            )
        if not math.isfinite(penalty):
            raise ValueError(f"penalty must be finite, got {penalty}.")
        low, high = search_box(bank, space)
        self.bank = bank
        self.objective_fn = objective_fn
        self.space: Space = space
        self.penalty = float(penalty)
        self.param_names = bank.dim_names
        self.objective_names = names
        super().__init__(
            objectives=[Objective(name) for name in names],
            params=[
                Parameter(name, bounds=bounds)
                for name, bounds in zip(
                    self.param_names, zip(low, high, strict=True), strict=True
                )
            ],
        )

    def evaluate_with_lists(self, param_list: Sequence[float]) -> list[float]:
        """Objective values of an individual (one value per ``param_names``)."""
        ps = individual_to_instance(self.bank, param_list, space=self.space)
        if not self.bank.is_feasible(ps):
            return [self.penalty] * len(self.objective_names)
        values = self._as_list(self.objective_fn(ps))
        if any(v >= self.penalty for v in values if math.isfinite(v)):
            warnings.warn(
                "An objective value is at or above BankEvaluator's penalty, so "
                "infeasible individuals can beat feasible ones. Raise penalty=.",
                RuntimeWarning,
                stacklevel=2,
            )
        return [v if math.isfinite(v) else self.penalty for v in values]

    def evaluate_with_dicts(self, param_dict: Mapping[str, float]) -> dict[str, float]:
        """Like :meth:`evaluate_with_lists`, by parameter and objective name."""
        values = self.evaluate_with_lists([param_dict[n] for n in self.param_names])
        return dict(zip(self.objective_names, values, strict=True))

    def init_simulator_and_evaluate_with_lists(
        self, param_list: Sequence[float]
    ) -> list[float]:
        """The method BluePyOpt's optimisers call for each individual.

        Start any simulator inside ``objective_fn``.
        """
        return self.evaluate_with_lists(param_list)

    def _as_list(self, result: Any) -> list[float]:
        names = self.objective_names
        if isinstance(result, Mapping):
            missing = [n for n in names if n not in result]
            if missing:
                raise ValueError(f"objective_fn returned no value for {missing}.")
            result = [result[n] for n in names]
        values = [float(v) for v in np.atleast_1d(result)]
        if len(values) != len(names):
            raise ValueError(
                f"objective_fn returned {len(values)} value(s), expected "
                f"{len(names)}: {names}."
            )
        return values


__all__ = ["BankEvaluator", "hof_to_dataframe", "individual_to_instance"]
