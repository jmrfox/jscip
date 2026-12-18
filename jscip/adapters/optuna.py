"""Optimize a bank's parameters with Optuna (TPE, NSGA-II, ...).

Optuna asks for parameters one at a time inside an objective function.
:func:`params_from_trial` makes those calls for every sampled parameter of a
:class:`~jscip.ParameterBank` and returns the complete ``ParameterSet``, with
fixed and derived parameters filled in. On a finished trial it reads that
trial's values back::

    import optuna
    from jscip.adapters.optuna import (
        enqueue_design,
        make_objective,
        params_from_trial,
    )

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    enqueue_design(study, bank, 16, seed=0)
    study.optimize(make_objective(bank, loss), n_trials=200)
    best = params_from_trial(bank, study.best_trial)

**Priors.** An Optuna search space has bounds and a linear or log scale, and
nothing else, so only those carry over from the bank. A normal prior on a
range is searched as if it were uniform on that range. Use
:func:`enqueue_design` to start the study from points that follow the prior.

Needs the ``optuna`` extra: ``pip install "jscip[optuna] @ git+https://github.com/jmrfox/jscip.git"``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
import pandas as pd

from .._install import install_hint
from ..constraints import as_constraint
from ..parameters import IndependentScalarParameter, IndependentVectorParameter

if TYPE_CHECKING:
    from .._rng import SeedLike
    from ..bank import ParameterBank
    from ..parameter_set import ParameterSet


class _Dim(NamedTuple):
    """One Optuna parameter: a sampled scalar, or one element of a vector."""

    name: str
    low: float
    high: float
    log: bool
    kind: str  # "float", "int" or "bool"

    def suggest(self, trial: Any) -> Any:
        if self.kind == "bool":
            choices = [b for b in (False, True) if self.low <= b <= self.high]
            return trial.suggest_categorical(self.name, choices)
        if self.kind == "int":
            return trial.suggest_int(self.name, int(self.low), int(self.high))
        return trial.suggest_float(self.name, self.low, self.high, log=self.log)


def _search_space(bank: ParameterBank) -> list[_Dim]:
    """The bank's sampled dimensions, in the order of ``bank.dim_names``."""
    kinds: list[str] = []
    for name in bank.sampled:
        p = bank[name]
        assert isinstance(p, (IndependentScalarParameter, IndependentVectorParameter))
        size = p.size if isinstance(p, IndependentVectorParameter) else 1
        kinds.extend([str(p.param_type)] * size)
    dims = [
        _Dim(name, float(low), float(high), bool(log), kind)
        for name, low, high, log, kind in zip(
            bank.dim_names,
            bank.lower_bounds,
            bank.upper_bounds,
            bank.log_scale_mask,
            kinds,
            strict=True,
        )
    ]
    bad = [
        d.name
        for d in dims
        if not (np.isfinite(d.low) and np.isfinite(d.high)) or (d.log and d.low <= 0)
    ]
    if bad:
        raise ValueError(
            "Optuna needs finite bounds (positive for scale='log'); "
            f"give a range to {bad}."
        )
    return dims


def params_from_trial(bank: ParameterBank, trial: Any) -> ParameterSet:
    """The ``ParameterSet`` of an Optuna trial: asked for, or read back.

    On a running trial, this asks the trial for every sampled parameter of
    ``bank``.

    Float parameters use ``suggest_float`` (``log=True`` for
    ``scale="log"``), int parameters ``suggest_int`` and bool parameters
    ``suggest_categorical``. Vectors are suggested one element at a time,
    named as in ``bank.dim_names`` (``"g_syn[0]"``).

    A finished trial gives back its own values, so
    ``params_from_trial(bank, study.best_trial)`` is the best
    ``ParameterSet``.

    Args:
        bank: The parameter bank. Every sampled parameter needs finite bounds.
        trial: An Optuna trial.

    Returns:
        The complete ``ParameterSet``, with fixed values filled in and
        derived values computed. Constraints are not checked here; see
        :func:`make_objective`.

    Raises:
        ValueError: If a sampled parameter has no finite bounds.
    """
    values = [d.suggest(trial) for d in _search_space(bank)]
    return bank.array_to_instance(np.array(values, dtype=float))


def suggest(bank: ParameterBank, trial: Any) -> ParameterSet:
    """Deprecated alias of :func:`params_from_trial`.

    .. deprecated:: 0.3.0
        Use :func:`params_from_trial`. ``suggest`` will be removed in a
        later release.
    """
    warnings.warn(
        "jscip.adapters.optuna.suggest is deprecated; use params_from_trial, "
        "which does the same.",
        DeprecationWarning,
        stacklevel=2,
    )
    return params_from_trial(bank, trial)


def enqueue_design(
    study: Any,
    bank: ParameterBank,
    n: int,
    method: str = "sobol",
    *,
    seed: SeedLike = None,
    rng: SeedLike = None,
) -> pd.DataFrame:
    """Queue points from the bank's prior or a design as the next trials.

    The points follow each parameter's prior, which Optuna's own search
    space cannot express, and they satisfy the bank's constraints. Optuna
    runs them, in order, before its sampler suggests anything. TPE counts
    them towards its ``n_startup_trials``.

    Args:
        study: The Optuna study.
        bank: The parameter bank. Every sampled parameter needs finite bounds.
        n: Number of points, as in :meth:`ParameterBank.design` (for
            ``"grid"``, the number per dimension). A design drops the points
            that break a constraint, so fewer than ``n`` may be queued;
            ``"prior"`` always gives ``n``.
        method: ``"sobol"``, ``"lhs"``, ``"halton"`` or ``"grid"`` for a
            design, or ``"prior"`` for random draws from
            :meth:`ParameterBank.sample`. Banks with an ``"mvnormal"`` vector
            need ``"prior"``.
        seed: Seed for reproducible points.
        rng: A ``numpy.random.Generator`` to draw from (advances it).

    Returns:
        The queued parameter sets, one row per trial.

    Raises:
        ValueError: If no design point satisfies the constraints, or a
            sampled parameter has no finite bounds.
    """
    dims = _search_space(bank)
    if method == "prior":
        points = bank.sample(n, seed=seed, rng=rng)
    else:
        points = bank.design(n, method=method, seed=seed, rng=rng)  # type: ignore[arg-type]
    x = bank.to_array(points)
    if len(x) == 0:
        raise ValueError(
            f"The constraints reject every point of the {method!r} design; "
            "raise n or use method='prior'."
        )
    casts = {"float": float, "int": int, "bool": bool}
    for row in x:
        study.enqueue_trial(
            {d.name: casts[d.kind](v) for d, v in zip(dims, row, strict=True)}
        )
    return bank.array_to_dataframe(x)


def _params_array(dims: list[_Dim], trial: Any) -> np.ndarray:
    return np.array([trial.params[d.name] for d in dims], dtype=float)


def constraints_func(bank: ParameterBank) -> Callable[[Any], list[float]]:
    """The bank's constraints as a ``constraints_func`` for Optuna samplers.

    Pass it to a sampler that supports constraints, such as
    ``TPESampler(constraints_func=...)`` or ``NSGAIISampler``. It returns one
    number per constraint: 0.0 if satisfied, 1.0 if broken. Constraints are
    true or false, so samplers learn how many are broken, not by how much.
    A trial pruned before it got all the bank's parameters counts as breaking
    every constraint.

    Optuna 5 deprecates the samplers' ``constraints_func`` argument. There,
    :func:`make_objective` reports the constraints itself and this function
    is not needed.

    Args:
        bank: The parameter bank.

    Returns:
        A function from a finished trial to a list of floats.
    """

    def func(trial: Any) -> list[float]:
        dims = _search_space(bank)
        if any(d.name not in trial.params for d in dims):
            return [1.0] * len(bank.constraints)
        x = _params_array(dims, trial)
        return [0.0 if ok else 1.0 for ok in bank.evaluate_constraints(x)]

    return func


def _import_optuna() -> Any:
    try:
        import optuna
    except ImportError as e:
        raise ImportError(
            "This needs Optuna. Install it with: " + install_hint("optuna")
        ) from e
    return optuna


def _worst_values(trial: Any) -> float | tuple[float, ...]:
    worst = tuple(
        float("-inf") if d.name == "MAXIMIZE" else float("inf")
        for d in trial.study.directions
    )
    return worst if len(worst) > 1 else worst[0]


def make_objective(
    bank: ParameterBank,
    fn: Callable[[ParameterSet], Any],
    *,
    infeasible: Literal["prune", "penalty"] = "prune",
    penalty: float | Sequence[float] | None = None,
) -> Callable[[Any], Any]:
    """Turn a function of a ``ParameterSet`` into an Optuna objective.

    The objective suggests a parameter set, checks the bank's constraints and
    calls ``fn`` only if they all hold, so no simulation is spent on an
    infeasible set. With Optuna 5 or later it also reports the constraints
    with ``trial.set_constraint``: samplers that support constraints learn
    from them, and ``study.best_trial`` is always feasible.

    Args:
        bank: The parameter bank.
        fn: Takes the complete ``ParameterSet`` and returns the objective
            value, or one value per direction for a multi-objective study.
        infeasible: What to do when a constraint is broken. ``"prune"`` marks
            the trial as pruned, without a value. TPE learns from pruned
            trials; NSGA-II ignores them, so use ``"penalty"`` there.
            ``"penalty"`` completes the trial with ``penalty`` as its value.
        penalty: The value for infeasible sets, one per direction for a
            multi-objective study. By default the worst possible: ``inf``
            when minimizing, ``-inf`` when maximizing. Only with
            ``infeasible="penalty"``.

    Returns:
        A function to pass to ``study.optimize``.

    Raises:
        ImportError: If Optuna is not installed.
        ValueError: If the options are invalid.
    """
    if infeasible not in ("prune", "penalty"):
        raise ValueError(
            f"infeasible must be 'prune' or 'penalty', got {infeasible!r}."
        )
    if penalty is not None and infeasible != "penalty":
        raise ValueError("penalty needs infeasible='penalty'.")
    optuna = _import_optuna()

    def objective(trial: Any) -> Any:
        ps = params_from_trial(bank, trial)
        ok = bank.evaluate_constraints(ps)
        if hasattr(trial, "set_constraint"):
            for i, (c, satisfied) in enumerate(zip(bank.constraints, ok, strict=True)):
                # Databases limit the key to 512 characters.
                label = f"{i}: {as_constraint(c).name}"[:200]
                trial.set_constraint(label, 0.0 if satisfied else 1.0)
        if ok.all():
            return fn(ps)
        if infeasible == "prune":
            raise optuna.TrialPruned("The parameter set breaks a constraint.")
        return _worst_values(trial) if penalty is None else penalty

    return objective


def _can_rebuild(bank: ParameterBank, dims: list[_Dim], trial: Any) -> bool:
    """Whether derived values and constraints can be computed for ``trial``."""
    try:
        bank.is_feasible(_params_array(dims, trial))
    except Exception:  # noqa: BLE001 - user code; it may be why the trial failed
        return False
    return True


def study_to_dataframe(
    bank: ParameterBank, study: Any, *, prefix: str = ""
) -> pd.DataFrame:
    """The study's trials as complete parameter sets with their results.

    Unlike ``study.trials_dataframe()``, the parameters have the bank's names,
    types and order, vectors are whole, and fixed and derived parameters are
    included (computed from the bank as it is now). The frame can go back
    into the bank, for example ``bank.log_prob(df)``.

    Args:
        bank: The parameter bank the study was run with.
        study: The Optuna study, single- or multi-objective.
        prefix: Put before the names of the result columns. Use it when the
            bank has a parameter called ``"value"``, ``"state"`` or
            ``"feasible"``.

    Returns:
        One row per trial, indexed by trial ``number``. After the parameters
        come ``state`` (``"COMPLETE"``, ``"PRUNED"``, ...), ``feasible``
        (whether the bank's constraints hold) and the objective: ``value``,
        or ``values_0``, ``values_1``, ... for a multi-objective study, with
        the study's metric names instead of numbers if it has them. Trials
        without a value have NaN. Trials that never got all their parameters
        (still queued, or failed early) are left out, and so are failed
        trials whose derived values cannot be computed.

    Raises:
        ValueError: If a completed trial lacks one of the bank's parameters,
            or a result column has the name of a parameter.
    """
    dims = _search_space(bank)
    trials = []
    for t in study.trials:
        missing = [d.name for d in dims if d.name not in t.params]
        if not missing:
            if t.state.name != "FAIL" or _can_rebuild(bank, dims, t):
                trials.append(t)
        elif t.state.name == "COMPLETE":
            raise ValueError(
                f"Trial {t.number} has no value for {missing}. Was the study "
                "run with a different bank?"
            )

    k = len(study.directions)
    names = ["value"]
    if k > 1:
        names = [f"values_{name}" for name in study.metric_names or range(k)]
    columns = [prefix + c for c in ("state", "feasible", *names)]
    clash = sorted(set(columns) & set(bank.names))
    if clash:
        raise ValueError(
            f"The bank has parameters named like result columns: {clash}. "
            "Pass prefix=, for example prefix='trial_'."
        )

    x = np.array([_params_array(dims, t) for t in trials], dtype=float)
    x = x.reshape(len(trials), len(dims))
    df = bank.array_to_dataframe(x)
    values = np.full((len(trials), k), np.nan)
    for i, t in enumerate(trials):
        if t.values is not None:
            values[i] = t.values
    df[columns[0]] = [t.state.name for t in trials]
    df[columns[1]] = bank.is_feasible(x)
    for j, column in enumerate(columns[2:]):
        df[column] = values[:, j]
    df.index = pd.Index([t.number for t in trials], name="number", dtype=int)
    return df
