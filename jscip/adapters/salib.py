"""Global sensitivity analysis of a bank's parameters with SALib.

Needs the ``salib`` extra. A typical use, where ``simulate`` is your model::

    df = sample(bank, "sobol", 1024, seed=0)      # full parameter sets
    Y = [simulate(ps) for _, ps in df.iterrows()]  # one output per row
    analyze(bank, "sobol", Y, df)                 # S1, ST per parameter

:func:`sample` lets SALib build its design in the unit cube, then maps each
coordinate through its parameter's prior (inverse CDF). SALib does the same
internally for the distributions it knows, so this gives the same points and
also covers priors SALib lacks (gamma, integers, truncated lognormals).
It follows that a ``scale="log"`` parameter with its default log-uniform prior
is analysed in log space: equal steps of the design are equal ratios of the
parameter. Constraints cannot be applied, because these designs lose their
meaning when rows are dropped; see ``constraints`` in :func:`sample`.
"""

from __future__ import annotations

import operator
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from .._install import install_hint
from ..distributions import is_log_uniform
from ..parameters import IndependentScalarParameter, IndependentVectorParameter

if TYPE_CHECKING:
    from .._rng import SeedLike
    from ..bank import ParameterBank
    from ..distributions import ScalarPrior

__all__ = ["analyze", "from_salib_unit", "sample", "to_salib_problem"]

Method = Literal["sobol", "morris", "fast", "latin"]

#: Morris warns about int and bool parameters with fewer values than this.
_FEW_VALUES = 20

#: Key in ``DataFrame.attrs`` holding the design's description.
ATTRS_KEY = "jscip_salib"

# method -> (SALib sampler module, SALib analysis module, does it take X?,
#            options that the sampler and the analysis must agree on)
_METHODS: dict[str, tuple[str, str, bool, tuple[str, ...]]] = {
    "sobol": ("sobol", "sobol", False, ("calc_second_order",)),
    "morris": ("morris", "morris", True, ("num_levels",)),
    "fast": ("fast_sampler", "fast", False, ("M",)),
    "latin": ("latin", "rbd_fast", True, ()),
}


def _salib(module: str) -> Any:
    try:
        return import_module(f"SALib.{module}")
    except ImportError as e:
        raise ImportError(
            "jscip.adapters.salib needs SALib. Install it with: "
            + install_hint("salib")
        ) from e


@contextmanager
def _keep_global_numpy_state() -> Iterator[None]:
    """Undo the ``np.random.seed`` calls that some SALib functions make."""
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)


def _salib_seed(seed: SeedLike) -> int:
    # SALib treats seed 0 as "no seed" in places, so never return 0.
    return int(np.random.default_rng(seed).integers(1, 2**31))


def _sampled(
    bank: ParameterBank,
) -> list[tuple[str, IndependentScalarParameter | IndependentVectorParameter]]:
    out: list[tuple[str, IndependentScalarParameter | IndependentVectorParameter]] = []
    for name in bank.sampled:
        p = bank[name]
        assert isinstance(p, (IndependentScalarParameter, IndependentVectorParameter))
        out.append((name, p))
    if not out:
        raise ValueError("The bank has no sampled parameters to analyse.")
    return out


# ---------------------------------------------------------------- problem


def _scalar_dist(prior: ScalarPrior) -> tuple[str, list[float]] | None:
    """SALib's name and ``bounds`` entry for a prior, or None if it has none."""
    frozen = prior.dist
    family = getattr(getattr(frozen, "dist", None), "name", None)
    low, high = prior.support
    if family == "uniform":
        return "unif", [low, high]
    if is_log_uniform(frozen):
        return "logunif", [low, high]
    if family not in ("norm", "truncnorm", "lognorm", "triang"):
        return None
    shapes, loc, scale = frozen.dist._parse_args(*frozen.args, **frozen.kwds)
    loc, scale = float(loc), float(scale)
    truncated = (low, high) != tuple(float(v) for v in frozen.support())
    if family == "truncnorm" or (family == "norm" and truncated):
        return "truncnorm", [low, high, loc, scale]
    if family == "norm":
        return "norm", [loc, scale]
    if truncated:
        return None
    if family == "lognorm":
        if loc != 0:
            return None
        return "lognorm", [float(np.log(scale)), float(shapes[0])]
    # triang: SALib refuses a negative upper end and a peak at the upper end.
    peak = float(shapes[0])
    return ("triang", [low, high, peak]) if high >= 0 and peak < 1 else None


def to_salib_problem(
    bank: ParameterBank, *, space: Literal["raw", "unit"] = "raw"
) -> dict[str, Any]:
    """Describe the bank's sampled parameters as a SALib problem.

    You only need this to call SALib yourself; :func:`sample` and
    :func:`analyze` build their own.

    Args:
        bank: The parameter bank. Constraints are not part of a SALib problem.
        space: ``"raw"`` describes each prior in the parameter's own units:
            uniform (``unif``), log-uniform, the default for ``scale="log"``
            (``logunif``), normal (``norm``), normal with a range and scipy's
            ``truncnorm`` (``truncnorm``), and lognormal and ``triang``
            without a range (``lognorm``, ``triang``). Other priors, and int
            and bool parameters, have no SALib equivalent and raise.
            ``"unit"`` works for every prior but ``mvnormal``: all dimensions
            are uniform on [0, 1], to be mapped to parameter values with
            :func:`from_salib_unit`.

    Returns:
        A dict with ``num_vars``, ``names`` (the bank's ``dim_names``),
        ``bounds`` and ``dists``.
    """
    if space not in ("raw", "unit"):
        raise ValueError(f'space must be "raw" or "unit", got {space!r}.')
    entries: list[tuple[str, list[float]] | None] = []
    for name, p in _sampled(bank):
        if isinstance(p, IndependentVectorParameter):
            if p.distribution != "uniform":
                raise ValueError(
                    f"{name!r} is an 'mvnormal' vector. SALib's designs need "
                    "independent parameters."
                )
            kind = "logunif" if p.scale == "log" else "unif"
            for low, high in zip(*p.bounds, strict=True):
                is_float = p.param_type == "float"
                entries.append((kind, [float(low), float(high)]) if is_float else None)
        else:
            assert p.prior is not None
            entries.append(_scalar_dist(p.prior))
    names = bank.dim_names
    if space == "unit":
        entries = [("unif", [0.0, 1.0]) for _ in names]
    missing = [n for n, e in zip(names, entries, strict=True) if e is None]
    if missing:
        raise ValueError(
            f"SALib has no distribution for the priors of {missing}. Use "
            'space="unit" with from_salib_unit(), or sample(), which handles '
            "every prior."
        )
    found = [e for e in entries if e is not None]
    return {
        "num_vars": len(names),
        "names": names,
        "bounds": [bounds for _, bounds in found],
        "dists": [dist for dist, _ in found],
    }


def _through_priors(bank: ParameterBank, u: np.ndarray) -> np.ndarray:
    columns = []
    j = 0
    for _, p in _sampled(bank):
        if isinstance(p, IndependentVectorParameter):
            columns.append(p.ppf(u[:, j : j + p.size]))
            j += p.size
        else:
            columns.append(p.ppf(u[:, j])[:, None])
            j += 1
    return np.hstack(columns).astype(float)


def _pick(names: list[str], mask: np.ndarray) -> list[str]:
    return [name for name, m in zip(names, mask, strict=True) if m]


def from_salib_unit(bank: ParameterBank, u: np.ndarray) -> pd.DataFrame:
    """Map points of a ``space="unit"`` problem to full parameter sets.

    Each column goes through its parameter's inverse CDF. This differs from
    ``bank.from_unit``, which maps the box linearly (or in log10) and ignores
    the shape of the prior.

    Args:
        bank: The bank the problem was made from.
        u: Array of shape ``(n, bank.dim)`` with values in [0, 1]. Exactly 0
            or 1 needs a prior that is finite on that side.

    Returns:
        One row per point, with fixed and derived parameters included.
    """
    u = np.asarray(u, dtype=float)
    if u.ndim != 2 or u.shape[1] != bank.dim:
        raise ValueError(f"u has shape {u.shape}; expected (n, {bank.dim}).")
    if not ((u >= 0) & (u <= 1)).all():
        raise ValueError("u must hold quantiles in [0, 1].")
    at_edge = ((u == 0) & np.isinf(bank.lower_bounds)) | (
        (u == 1) & np.isinf(bank.upper_bounds)
    )
    if at_edge.any():
        unbounded = _pick(bank.dim_names, at_edge.any(axis=0))
        raise ValueError(
            "The design has points at the very edge of each prior, which must "
            f"be finite: give a range to {unbounded}."
        )
    return bank.array_to_dataframe(_through_priors(bank, u))


# ----------------------------------------------------------------- sample


def _check_method(method: str) -> None:
    if method not in _METHODS:
        raise ValueError(f"method must be one of {tuple(_METHODS)}, got {method!r}.")


def _unit_design(
    bank: ParameterBank, method: str, n: int, salib_seed: int, options: dict[str, Any]
) -> np.ndarray:
    problem = to_salib_problem(bank, space="unit")
    sampler = _salib(f"sample.{_METHODS[method][0]}")
    with _keep_global_numpy_state():
        u = sampler.sample(problem, n, seed=salib_seed, **options)
    return np.asarray(u, dtype=float)


def sample(
    bank: ParameterBank,
    method: Method,
    n: int,
    seed: SeedLike = None,
    *,
    constraints: Literal["raise", "warn", "ignore"] = "raise",
    **options: Any,
) -> pd.DataFrame:
    """Build a SALib design as a table of full parameter sets.

    Run the model once per row, in row order, and pass the outputs to
    :func:`analyze` with this same table.

    Args:
        bank: The parameter bank, with ``D = bank.dim`` sampled dimensions.
        method: ``"sobol"`` (Saltelli's scheme), ``"morris"`` (elementary
            effects), ``"fast"`` (extended FAST) or ``"latin"`` (Latin
            hypercube).
        n: Design size. The number of rows, so of model runs, is
            ``n * (D + 2)`` for ``"sobol"`` (use a power of 2),
            ``n * (D + 1)`` for ``"morris"`` (n trajectories), ``n * D`` for
            ``"fast"`` (n over ``4 * M**2``, so 65 or more by default) and
            ``n`` for ``"latin"``.
        seed: Int, ``SeedSequence`` or ``Generator`` for a reproducible design.
        constraints: What to do when the bank has constraints. These designs
            vary parameters independently over the whole box, and their
            estimators need every row, so infeasible rows cannot be dropped.
            ``"raise"`` (default) refuses, ``"warn"`` keeps every row and
            reports how many are infeasible, ``"ignore"`` keeps every row.
        **options: Passed to SALib's sampler, for example
            ``calc_second_order=True`` for ``"sobol"`` (``n * (2 * D + 2)``
            rows; off by default here, unlike SALib), ``num_levels`` for
            ``"morris"`` or ``M`` for ``"fast"``.

    Returns:
        A DataFrame with every parameter of the bank, derived ones included.
        ``df.attrs["jscip_salib"]`` records how to rebuild the design, which
        :func:`analyze` uses to check its input.

    Raises:
        ValueError: For constraints (see above), ``mvnormal`` vectors, or a
            design that reaches the edge of a prior with no finite edge, as
            ``"morris"`` does. Give that parameter a range.

    Warns:
        UserWarning: For ``"morris"`` with int or bool parameters that have
            fewer than 20 values. SALib divides each change in output by the
            step in quantile, but such a parameter makes its whole jump within
            one step. Its effects come out too large (1.5 times for a bool
            with the default ``num_levels=4``, more with more levels), and so
            does its ``sigma``.
    """
    _check_method(method)
    if constraints not in ("raise", "warn", "ignore"):
        raise ValueError(
            f'constraints must be "raise", "warn" or "ignore", got {constraints!r}.'
        )
    if bank.constraints and constraints == "raise":
        raise ValueError(
            "The bank has constraints, but sensitivity designs cannot drop "
            'infeasible rows. Pass constraints="ignore" to run the model on '
            'every row anyway ("warn" also counts the infeasible ones), or '
            "reparameterize so that the constraint always holds."
        )
    try:
        size = 0 if isinstance(n, (bool, np.bool_)) else operator.index(n)
    except TypeError:
        size = 0
    if size < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}.")
    if method == "sobol":
        options.setdefault("calc_second_order", False)

    salib_seed = _salib_seed(seed)
    u = _unit_design(bank, method, size, salib_seed, options)

    df = from_salib_unit(bank, u)
    if method == "morris":
        n_values = bank.upper_bounds - bank.lower_bounds + 1
        few = _pick(bank.dim_names, bank.integer_mask & (n_values < _FEW_VALUES))
        if few:
            warnings.warn(
                "Morris overstates the effects and sigma of int and bool "
                f"parameters with few values: {few}. Compare them with other "
                'parameters using "sobol".',
                UserWarning,
                stacklevel=2,
            )
    if bank.constraints and constraints == "warn":
        infeasible = int((~bank.is_feasible(df)).sum())
        if infeasible:
            warnings.warn(
                f"{infeasible} of {len(df)} design rows break the bank's "
                "constraints; they were kept because the analysis needs every row.",
                UserWarning,
                stacklevel=2,
            )
    df.attrs[ATTRS_KEY] = {
        "method": method,
        "n": size,
        "salib_seed": salib_seed,
        "options": dict(options),
    }
    return df


# ---------------------------------------------------------------- analyze


def _changed_fixed(bank: ParameterBank, samples: pd.DataFrame) -> list[str]:
    """Fixed parameters whose column in ``samples`` is not the bank's value."""
    changed = []
    for name in bank.independent_names:
        if name in bank.sampled or name not in samples.columns:
            continue
        value = np.asarray(bank.get_value(name), dtype=float)
        column = samples[name].to_numpy()
        if value.ndim:
            same = all(np.shape(row) == value.shape for row in column)
            column = np.stack(list(column)) if same else column
        else:
            same = True
        if not same or not np.allclose(
            column.astype(float), value, rtol=1e-9, atol=0, equal_nan=True
        ):
            changed.append(name)
    return changed


def _rebuild_design(
    bank: ParameterBank, method: str, samples: pd.DataFrame
) -> tuple[np.ndarray, dict[str, Any]]:
    """The unit design behind ``samples``, after checking that they match."""
    info = samples.attrs.get(ATTRS_KEY)
    if info is None:
        raise ValueError(
            "These samples were not made by jscip.adapters.salib.sample(), or "
            f"lost their attrs[{ATTRS_KEY!r}] (a CSV file does not keep it). "
            "Rebuild them with the same bank, method, n, seed and options."
        )
    if info["method"] != method:
        raise ValueError(
            f"The samples are a {info['method']!r} design; they cannot be "
            f"analysed with method={method!r}."
        )
    u = _unit_design(bank, method, info["n"], info["salib_seed"], info["options"])
    matches = len(u) == len(samples) and set(bank.sampled) <= set(samples.columns)
    if matches:
        # Relative only: an absolute tolerance would swallow values near 1e-12.
        matches = np.allclose(
            bank.to_array(samples), _through_priors(bank, u), rtol=1e-9, atol=0
        )
    if not matches:
        raise ValueError(
            "The samples do not match the design they came from. Rows were "
            "dropped, reordered or edited, or the bank or the SALib version "
            "changed since sample()."
        )
    changed = _changed_fixed(bank, samples)
    if changed:
        raise ValueError(
            f"The fixed parameters {changed} have different values in the samples "
            "and in the bank. Use the bank that the samples were made with."
        )
    return u, info


def _check_outputs(method: str, Y: Any, samples: pd.DataFrame) -> np.ndarray:
    if isinstance(Y, pd.Series) and not Y.index.equals(samples.index):
        raise ValueError("Y's index differs from the samples' index.")
    y = np.asarray(Y, dtype=float)
    if y.shape != (len(samples),):
        raise ValueError(
            f"Y has shape {y.shape}; expected one value per row of samples, "
            f"({len(samples)},). Analyse one output at a time."
        )
    bad = int((~np.isfinite(y)).sum())
    if bad:
        raise ValueError(
            f"Y has {bad} non-finite values. The analysis needs every row, so "
            "give failed runs a finite value that makes sense for the output."
        )
    if method != "morris" and (y == y[0]).all():
        raise ValueError(
            f"Y is constant ({y[0]:g}), so it has no variance to attribute to "
            "the parameters."
        )
    return y


def analyze(
    bank: ParameterBank,
    method: Method,
    Y: Any,
    samples: pd.DataFrame,
    *,
    second_order: bool = False,
    seed: SeedLike = None,
    **options: Any,
) -> pd.DataFrame:
    """Compute sensitivity indices from model outputs.

    Args:
        bank: The bank given to :func:`sample`.
        method: The method given to :func:`sample`. ``"latin"`` samples are
            analysed with RBD-FAST (first-order indices only).
        Y: One finite output per row of ``samples``, in the same order. It
            must vary, except for ``"morris"``.
        samples: The table from :func:`sample`. Added columns are fine. The
            design is rebuilt and compared with it, so dropped or reordered
            rows, and sampled or fixed values that differ from the bank's,
            raise instead of giving wrong indices. Derived values are not
            compared.
        second_order: Return the pairwise Sobol indices instead. Needs
            samples made with ``calc_second_order=True``.
        seed: Seed for the bootstrap confidence intervals. By default they
            are reproducible too, seeded from the design.
        **options: Passed to SALib's analysis, for example ``num_resamples``
            or ``conf_level``. Options that belong to the design
            (``calc_second_order``, ``num_levels``, ``M`` for ``"fast"``) are
            taken from ``samples``.

    Returns:
        One row per sampled dimension, indexed by the bank's ``dim_names``.
        Columns are ``S1``, ``S1_conf``, ``ST`` and ``ST_conf`` for
        ``"sobol"`` and ``"fast"``, ``S1`` and ``S1_conf`` for ``"latin"``,
        and ``mu``, ``mu_star``, ``sigma`` and ``mu_star_conf`` for
        ``"morris"``, whose effects are the change in output over part of the
        prior's quantile range, scaled up to the full range 0 to 1. With
        ``second_order``, one row per pair of dimensions with columns ``S2``
        and ``S2_conf``.
    """
    _check_method(method)
    _, module, takes_x, shared = _METHODS[method]
    clash = [k for k in shared if k in options]
    if clash:
        raise ValueError(f"{clash} belong to the design: pass them to sample().")
    u, info = _rebuild_design(bank, method, samples)
    y = _check_outputs(method, Y, samples)
    if second_order and not info["options"].get("calc_second_order"):
        raise ValueError(
            'second_order needs samples made with sample(bank, "sobol", ..., '
            "calc_second_order=True)."
        )
    options.update({k: v for k, v in info["options"].items() if k in shared})
    salib_seed = info["salib_seed"] if seed is None else _salib_seed(seed)

    problem = to_salib_problem(bank, space="unit")
    args = (problem, u, y) if takes_x else (problem, y)
    analysis = _salib(f"analyze.{module}")
    with _keep_global_numpy_state():
        result = analysis.analyze(*args, seed=salib_seed, **options)

    names = bank.dim_names
    if second_order:
        i, j = np.triu_indices(len(names), k=1)
        return pd.DataFrame(
            {k: np.asarray(result[k], dtype=float)[i, j] for k in ("S2", "S2_conf")},
            index=pd.MultiIndex.from_arrays(
                [[names[a] for a in i], [names[b] for b in j]],
                names=["parameter_1", "parameter_2"],
            ),
        )
    if method == "morris":
        columns = ["mu", "mu_star", "sigma", "mu_star_conf"]
    else:
        columns = [k for k in ("S1", "S1_conf", "ST", "ST_conf") if k in result]
    return pd.DataFrame(
        {k: np.asarray(result[k], dtype=float) for k in columns},
        index=pd.Index(names, name="parameter"),
    )
