"""Space-filling designs and grids over a bank's sampled parameters.

:func:`design` draws ``n`` points in ``[0, 1]^dim`` with a quasi-Monte Carlo
method from :mod:`scipy.stats.qmc` (Sobol, Latin hypercube or Halton) and
maps each coordinate through its parameter's inverse CDF, so the points
follow the prior: uniform over a range, log-uniform for ``scale="log"``, or
the truncated distribution. ``method="grid"`` builds a full factorial grid
instead.
"""

from __future__ import annotations

import logging
import operator
from itertools import product
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import qmc

from ._batch import Batch
from .parameters import (
    IndependentScalarParameter,
    IndependentVectorParameter,
    cast_array,
)

if TYPE_CHECKING:
    from .bank import ParameterBank

logger = logging.getLogger(__name__)

METHODS = ("sobol", "lhs", "halton", "grid")


def _unit_points(
    d: int, n: int, method: str, rng: np.random.Generator, scramble: bool
) -> np.ndarray:
    if method == "sobol":
        sampler: qmc.QMCEngine = qmc.Sobol(d, scramble=scramble, rng=rng)
    elif method == "halton":
        sampler = qmc.Halton(d, scramble=scramble, rng=rng)
    else:
        sampler = qmc.LatinHypercube(d, scramble=scramble, rng=rng)
    return np.asarray(sampler.random(n))


def _map_through_priors(bank: ParameterBank, u: np.ndarray) -> np.ndarray:
    x = np.empty_like(u)
    j = 0
    for name, p in bank._sampled_params():
        if isinstance(p, IndependentVectorParameter):
            if p.distribution != "uniform":
                raise ValueError(
                    f"design() cannot map {name!r}: 'mvnormal' vectors have no "
                    "per-element inverse CDF. Use sample() for them."
                )
            x[:, j : j + p.size] = p.ppf(u[:, j : j + p.size])
            j += p.size
        else:
            col = u[:, j]
            if p.prior_vanishes_at_edges:
                # An unscrambled design has points at exactly 0 (and some at
                # 1). For a prior whose density is 0 at its support's edge
                # (lognormal, gamma at 0), move them to the middle of the
                # first (last) cell so every point has a finite density.
                half = 0.5 / len(col)
                col = np.clip(col, half, 1.0 - half)
            x[:, j] = p.ppf(col)
            j += 1
    return x


def scalar_grid_points(
    param: IndependentScalarParameter, n: int | None = None
) -> list[Any]:
    """Grid points for one scalar parameter.

    Uses the parameter's ``grid_points`` if set, otherwise ``n`` points:
    evenly spaced between finite bounds (log-spaced for
    ``grid_scale="log"``), or prior quantiles at ``(i + 0.5) / n`` when a
    bound is infinite. Int and bool values are rounded and deduplicated.
    """
    gp = param.grid_points
    if gp is None and n is None:
        raise ValueError(f"Parameter {param} has no grid_points specified.")
    if isinstance(gp, (list, tuple)) or (gp is not None and not isinstance(gp, int)):
        points = np.asarray(list(gp), dtype=float)
        if param.grid_scale == "log" and np.any(points <= 0):
            raise ValueError(
                f"Parameter {param} grid points must be positive for logarithmic scaling."
            )
    else:
        count = int(gp) if gp is not None else int(n)  # type: ignore[arg-type]
        if param.is_sampled:
            # The prior's support: integers inside the range for int
            # parameters, and e.g. [0, 1] for a beta prior on a wider range.
            low, high = (float(v) for v in param.bounds)
        elif param.range is not None:
            low, high = (float(v) for v in param.range)
        else:
            low, high = param.bounds
        if np.isfinite(low) and np.isfinite(high):
            if param.grid_scale == "log":
                if low <= 0 or high <= 0:
                    raise ValueError(
                        f"Parameter {param} must have positive range for logarithmic scaling."
                    )
                points = np.logspace(np.log10(low), np.log10(high), count)
            else:
                points = np.linspace(low, high, count)
            # 10 ** log10(high) can miss high by a rounding step.
            points = np.clip(points, low, high)
        else:
            points = param.ppf((np.arange(count) + 0.5) / count)
    values = cast_array(points, param.param_type)
    if param.param_type in ("int", "bool"):
        values = np.unique(values)
    return list(values.tolist())


def _vector_axis(p: IndependentVectorParameter, i: int, n: int) -> np.ndarray:
    low, high = p.bounds
    lo, hi = float(low[i]), float(high[i])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError("A grid over a vector parameter needs a finite range.")
    if p.scale == "log":
        pts = np.logspace(np.log10(lo), np.log10(hi), n)
    else:
        pts = np.linspace(lo, hi, n)
    pts = np.clip(pts, lo, hi)
    if p.param_type in ("int", "bool"):
        pts = np.unique(np.round(pts))
    return pts


def _grid(bank: ParameterBank, n: int) -> np.ndarray:
    axes: list[np.ndarray] = []
    for _, p in bank._sampled_params():
        if isinstance(p, IndependentVectorParameter):
            axes.extend(_vector_axis(p, i, n) for i in range(p.size))
        else:
            axes.append(np.asarray(scalar_grid_points(p, n), dtype=float))
    total = int(np.prod([len(a) for a in axes]))
    logger.info("Building a grid of %d points over %d dimensions", total, len(axes))
    return np.array(list(product(*axes)), dtype=float).reshape(total, len(axes))


def design(
    bank: ParameterBank,
    n: int,
    method: str = "sobol",
    *,
    rng: np.random.Generator,
    scramble: bool = True,
    drop_infeasible: bool = True,
) -> Any:
    """A space-filling design over ``bank``'s sampled parameters.

    Args:
        bank: The parameter bank.
        n: Number of points. For ``"sobol"`` a power of two keeps the
            sequence balanced (scipy warns otherwise). For ``"grid"`` it is
            the number of points per dimension for parameters without their
            own ``grid_points``, so the grid has up to ``n ** dim`` points.
        method: ``"sobol"``, ``"lhs"`` (Latin hypercube), ``"halton"`` or
            ``"grid"``.
        rng: Generator used to scramble/randomize the sequence.
        scramble: Randomize the Sobol/Halton/LHS points (recommended).
        drop_infeasible: Remove points that violate a constraint, so the
            result may have fewer than ``n`` rows. If ``False`` they are kept.

    Returns:
        The same types as :meth:`ParameterBank.sample` with an int size: a
        ``DataFrame``, or an array of shape ``(m, dim)`` in ``array_mode``.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}.")
    if isinstance(n, (bool, np.bool_)):
        raise ValueError("n must be a positive integer.")
    try:
        n = operator.index(n)
    except TypeError:
        raise ValueError("n must be a positive integer.") from None
    if n < 1:
        raise ValueError("n must be a positive integer.")
    d = bank.dim
    if d == 0:
        raise ValueError("The bank has no sampled parameters to design over.")
    if method == "grid":
        x = _grid(bank, n)
    else:
        x = _map_through_priors(bank, _unit_points(d, n, method, rng, scramble))
    batch = bank._array_to_batch(x)
    if drop_infeasible and bank.constraints:
        mask = bank._feasible(batch)
        dropped = int((~mask).sum())
        if dropped:
            logger.info(
                "design(): dropped %d of %d infeasible points", dropped, len(batch)
            )
        batch = batch.take(mask)
    return bank._output(batch, len(batch))


def hypergrid(bank: ParameterBank) -> list[Any]:
    """Cartesian product of the ``grid_points`` of sampled scalar parameters."""
    vector_sampled = [
        name
        for name, p in bank.parameters.items()
        if p.is_sampled and isinstance(p, IndependentVectorParameter)
    ]
    if vector_sampled:
        raise ValueError(
            f"Vector-valued parameters cannot be used in hypergrid: "
            f"{vector_sampled}. Only scalar parameters are supported."
        )
    active = {
        name: p
        for name, p in bank.parameters.items()
        if isinstance(p, IndependentScalarParameter)
        and p.is_sampled
        and p.grid_points is not None
    }
    if not active:
        raise ValueError(
            "No sampled parameters have grid_points specified. "
            "At least one sampled parameter must have grid_points set."
        )
    axes = {name: scalar_grid_points(p) for name, p in active.items()}
    points = list(product(*axes.values()))
    m = len(points)
    logger.info(
        "Generating hypergrid with %d points across %d parameters", m, len(axes)
    )
    cols: dict[str, np.ndarray] = {}
    for name in bank.independent_names:
        p = bank.parameters[name]
        assert isinstance(p, (IndependentScalarParameter, IndependentVectorParameter))
        if name in axes:
            k = list(axes).index(name)
            cols[name] = cast_array(np.array([pt[k] for pt in points]), p.param_type)
        else:
            cols[name] = bank._fixed_column(p, m)
    batch = bank._complete(Batch(cols, m))
    return batch.rows(bank._columns)
