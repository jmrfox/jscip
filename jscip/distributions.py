"""Prior distributions for scalar parameters.

A sampled scalar parameter draws from a *prior*: a univariate distribution,
optionally truncated to the parameter's ``range``. This module turns the
``distribution=`` argument of :class:`~jscip.IndependentScalarParameter` into
a :class:`ScalarPrior`, which offers everything the bank needs in vectorized
form: ``sample``, ``log_prob``, ``ppf`` (for space-filling designs) and the
support (for bounds).

Distributions are given as a config dict, so they can be saved to JSON or
YAML::

    {"kind": "normal", "loc": 0.0, "scale": 1.0}
    {"kind": "lognormal", "s": 0.5, "scale": 1e-3}

or as a frozen ``scipy.stats`` distribution (``stats.norm(0, 1)``), which is
stored by its scipy name and arguments when serialized.

Supported ``kind`` values and their keys:

| kind         | keys                   | parameter type  |
| ------------ | ---------------------- | --------------- |
| `uniform`    | `low`, `high`          | float           |
| `loguniform` | `low`, `high`          | float           |
| `normal`     | `loc`, `scale`         | float           |
| `lognormal`  | `s`, `scale`           | float           |
| `expon`      | `scale`                | float           |
| `gamma`      | `a`, `scale`           | float           |
| `beta`       | `a`, `b`               | float           |
| `bernoulli`  | `p`                    | bool            |
| `poisson`    | `mu`                   | int             |
| `binomial`   | `n`, `p`               | int             |
| `randint`    | `low`, `high`          | int (inclusive) |
| `scipy`      | `name`, `args`, `kwds` | float or int    |

``uniform``/``loguniform``/``randint`` may omit ``low``/``high`` when the
parameter has a ``range``. When a parameter has both a distribution and a
range, the distribution is truncated to the range and renormalized.

A sampled parameter with a log-uniform prior (``loguniform``, or scipy's
``loguniform``/``reciprocal`` without a ``loc``) has ``scale="log"``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

ParamType = str  # "int" | "float" | "bool"

_CONTINUOUS = {
    "uniform",
    "loguniform",
    "normal",
    "lognormal",
    "expon",
    "gamma",
    "beta",
}
_INT_ONLY = {"poisson", "binomial", "randint"}
_BOOL_ONLY = {"bernoulli"}
KINDS = sorted(_CONTINUOUS | _INT_ONLY | _BOOL_ONLY | {"scipy"})

#: Keys each kind accepts (besides ``kind``). Anything else is an error, so a
#: mistyped key such as ``"std"`` cannot silently fall back to a default.
ALLOWED_KEYS: dict[str, set[str]] = {
    "uniform": {"low", "high"},
    "loguniform": {"low", "high"},
    "normal": {"loc", "scale"},
    "lognormal": {"s", "scale"},
    "expon": {"scale"},
    "gamma": {"a", "scale"},
    "beta": {"a", "b"},
    "bernoulli": {"p"},
    "poisson": {"mu"},
    "binomial": {"n", "p"},
    "randint": {"low", "high"},
    "scipy": {"name", "args", "kwds"},
}


def _require(config: dict[str, Any], *keys: str) -> list[Any]:
    missing = [k for k in keys if config.get(k) is None]
    if missing:
        raise ValueError(f"Distribution {config.get('kind')!r} needs key(s) {missing}.")
    return [config[k] for k in keys]


def _bounds_from(
    config: dict[str, Any], range_: tuple[float, float] | None
) -> tuple[float, float]:
    low = config.get("low", None if range_ is None else range_[0])
    high = config.get("high", None if range_ is None else range_[1])
    if low is None or high is None:
        raise ValueError(
            f"Distribution {config['kind']!r} needs 'low' and 'high' "
            "when the parameter has no range."
        )
    if not (np.isfinite(low) and np.isfinite(high)):
        raise ValueError(
            f"Distribution {config['kind']!r} needs finite bounds, got {low}, {high}."
        )
    if not low < high:
        raise ValueError(
            f"A sampled parameter needs low < high, got {low}, {high}; "
            "use is_sampled=False for a fixed value."
        )
    return float(low), float(high)


def frozen_from_config(
    config: dict[str, Any], range_: tuple[float, float] | None
) -> Any:
    """Build a frozen ``scipy.stats`` distribution from a config dict."""
    kind = config.get("kind")
    unknown_kind = kind not in KINDS
    if unknown_kind:
        raise ValueError(f"Unknown distribution kind {kind!r}; use one of {KINDS}.")
    extra = set(config) - {"kind"} - ALLOWED_KEYS[str(kind)]
    if extra:
        raise ValueError(
            f"Distribution {kind!r} got unknown key(s) {sorted(extra)}; it accepts "
            f"{sorted(ALLOWED_KEYS[str(kind)])}."
        )
    if kind == "uniform":
        low, high = _bounds_from(config, range_)
        return stats.uniform(loc=low, scale=high - low)
    if kind == "loguniform":
        low, high = _bounds_from(config, range_)
        if low <= 0:
            raise ValueError("loguniform needs positive bounds.")
        return stats.loguniform(low, high)
    if kind == "normal":
        return stats.norm(loc=config.get("loc", 0.0), scale=config.get("scale", 1.0))
    if kind == "lognormal":
        (s,) = _require(config, "s")
        return stats.lognorm(s=s, scale=config.get("scale", 1.0))
    if kind == "expon":
        return stats.expon(scale=config.get("scale", 1.0))
    if kind == "gamma":
        (a,) = _require(config, "a")
        return stats.gamma(a=a, scale=config.get("scale", 1.0))
    if kind == "beta":
        a, b = _require(config, "a", "b")
        return stats.beta(a=a, b=b)
    if kind == "bernoulli":
        (p,) = _require(config, "p")
        return stats.bernoulli(p)
    if kind == "poisson":
        (mu,) = _require(config, "mu")
        return stats.poisson(mu=mu)
    if kind == "binomial":
        n, p = _require(config, "n", "p")
        return stats.binom(n=n, p=p)
    if kind == "randint":
        low, high = _bounds_from(config, range_)
        return stats.randint(int(np.ceil(low)), int(np.floor(high)) + 1)
    # kind == "scipy"
    (name,) = _require(config, "name")
    family = getattr(stats, str(name), None)
    if not isinstance(family, (stats.rv_continuous, stats.rv_discrete)):
        raise ValueError(f"scipy.stats has no distribution named {name!r}.")
    return family(*config.get("args", []), **config.get("kwds", {}))


def config_from_frozen(dist: Any) -> dict[str, Any]:
    """Describe a frozen ``scipy.stats`` distribution as a config dict."""
    family = getattr(dist, "dist", None)
    name = getattr(family, "name", None)
    if name is None or getattr(stats, name, None) is None:
        raise ValueError(
            f"Cannot serialize distribution {dist!r}: it is not a frozen "
            "scipy.stats distribution."
        )
    return {
        "kind": "scipy",
        "name": name,
        "args": [_plain(a) for a in dist.args],
        "kwds": {k: _plain(v) for k, v in dist.kwds.items()},
    }


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def is_discrete(dist: Any) -> bool:
    """Whether ``dist`` is a frozen discrete ``scipy.stats`` distribution."""
    return isinstance(getattr(dist, "dist", None), stats.rv_discrete)


def is_log_uniform(dist: Any) -> bool:
    """Whether ``dist`` (a config dict or frozen distribution) is flat in log(x).

    A log-uniform distribution shifted by a non-zero ``loc`` is not.
    """
    if isinstance(dist, dict):
        if dist.get("kind") == "loguniform":
            return True
        if dist.get("kind") != "scipy":
            return False
        dist = frozen_from_config(dist, None)
    name = getattr(getattr(dist, "dist", None), "name", "")
    return name in ("loguniform", "reciprocal") and _loc(dist) == 0


def check_kind_matches_type(kind: str, param_type: ParamType) -> None:
    """Reject distributions that cannot produce values of ``param_type``."""
    if kind in _BOOL_ONLY and param_type != "bool":
        raise ValueError(
            f"Distribution {kind!r} produces 0/1 values; use it with a bool "
            f"parameter (got param_type={param_type!r})."
        )
    if kind in _INT_ONLY and param_type != "int":
        raise ValueError(
            f"Distribution {kind!r} is discrete; use it with an int parameter "
            f"(got param_type={param_type!r})."
        )
    if kind in _CONTINUOUS and param_type != "float":
        raise ValueError(
            f"Distribution {kind!r} is continuous; use it with a float "
            f"parameter (got param_type={param_type!r})."
        )


class ScalarPrior:
    """A univariate distribution, optionally truncated to ``[low, high]``.

    Sampling and ``ppf`` use the inverse CDF restricted to the truncation
    interval, so truncation is exact and needs no rejection.

    Args:
        dist: A frozen ``scipy.stats`` distribution.
        range_: Optional ``(low, high)`` truncation interval (inclusive).
    """

    def __init__(self, dist: Any, range_: tuple[float, float] | None = None):
        self.dist = dist
        self.discrete = is_discrete(dist)
        support_low, support_high = (float(x) for x in dist.support())
        if np.isnan(support_low) or np.isnan(support_high):
            raise ValueError(
                f"Distribution {dist!r} has invalid parameters (for example a "
                "scale <= 0): its support is undefined."
            )
        self._flat = getattr(getattr(dist, "dist", None), "name", "") == "uniform"
        self._log_flat = is_log_uniform(dist)
        if range_ is None:
            low, high = support_low, support_high
        else:
            low, high = float(range_[0]), float(range_[1])
            if self.discrete:
                low, high = float(np.ceil(low)), float(np.floor(high))
            # scipy computes e.g. a uniform's top as loc + scale, which can
            # miss the declared bound by a rounding step: snap to the range.
            width = high - low
            if _close(low, support_low, width):
                support_low = low
            if _close(high, support_high, width):
                support_high = high
            low, high = max(low, support_low), min(high, support_high)
            if low > high:
                raise ValueError(
                    f"Range {range_} does not overlap the distribution's "
                    f"support ({support_low}, {support_high})."
                )
        self.low, self.high = low, high
        self._truncated = (low, high) != (support_low, support_high)
        # In the upper tail, differences of CDFs near 1 lose precision; use
        # the survival function (1 - CDF) there instead.
        self._use_sf = (
            not self.discrete and np.isfinite(low) and low > float(dist.median())
        )
        if self._use_sf:
            self._edge_low = float(dist.sf(low))
            self._edge_high = float(dist.sf(high)) if np.isfinite(high) else 0.0
            mass = self._edge_low - self._edge_high
        else:
            below = low - 1 if self.discrete else low
            self._edge_low = float(dist.cdf(below)) if np.isfinite(below) else 0.0
            self._edge_high = float(dist.cdf(high)) if np.isfinite(high) else 1.0
            mass = self._edge_high - self._edge_low
        if not mass > 0:
            raise ValueError(f"The distribution has no probability inside {range_}.")
        self._mass = mass
        self._log_mass = float(np.log(mass)) if self._truncated else 0.0

    @property
    def support(self) -> tuple[float, float]:
        """Lowest and highest value the prior can produce (may be infinite)."""
        return self.low, self.high

    def ppf(self, u: np.ndarray) -> np.ndarray:
        """Map ``u`` in [0, 1] to values through the (truncated) inverse CDF.

        The result is always finite and inside the support: ``u`` of exactly
        0 or 1 on an unbounded side maps to the most extreme finite quantile.
        """
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        if self._flat and np.isfinite(self.low) and np.isfinite(self.high):
            x = self.low + u * (self.high - self.low)
        elif self._log_flat:
            lo, hi = np.log(self.low), np.log(self.high)
            x = np.exp(lo + u * (hi - lo))
        else:
            tiny = np.finfo(float).tiny
            if self._use_sf:
                q = self._edge_low - u * self._mass
                if not np.isfinite(self.high):
                    q = np.maximum(q, tiny)
                x = np.asarray(self.dist.isf(q), dtype=float)
            else:
                q = self._edge_low + u * self._mass
                if not np.isfinite(self.low):
                    q = np.maximum(q, tiny)
                if not np.isfinite(self.high):
                    q = np.minimum(q, np.nextafter(1.0, 0.0))
                x = np.asarray(self.dist.ppf(q), dtype=float)
        return np.asarray(np.clip(x, self.low, self.high), dtype=float)

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``size`` values."""
        if not self._truncated and not (self._flat or self._log_flat):
            return np.asarray(self.dist.rvs(size=size, random_state=rng))
        return self.ppf(rng.uniform(size=size))

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        """Log density (or mass) of ``x``; ``-inf`` outside the interval."""
        x = np.asarray(x, dtype=float)
        inside = (x >= self.low) & (x <= self.high)
        with np.errstate(divide="ignore", invalid="ignore"):
            if self._flat:
                lp = np.full(x.shape, -np.log(self.high - self.low))
            elif self._log_flat:
                lp = -np.log(x) - np.log(np.log(self.high) - np.log(self.low))
            elif self.discrete:
                lp = self.dist.logpmf(x) - self._log_mass
            else:
                lp = self.dist.logpdf(x) - self._log_mass
        lp = np.where(inside, lp, -np.inf)
        return np.asarray(lp, dtype=float)


def _close(a: float, b: float, width: float) -> bool:
    """Equal up to a few rounding steps of ``loc + scale``.

    The tolerance is relative to the numbers themselves and to the range's
    width, never absolute, so bounds of 1e-10 and 0 (in siemens or farads)
    stay different.
    """
    if not (np.isfinite(a) and np.isfinite(b)):
        return a == b
    scale = max(abs(a), abs(b), abs(width) if np.isfinite(width) else 0.0)
    return bool(abs(a - b) <= 16 * np.finfo(float).eps * scale)


def _loc(dist: Any) -> float:
    """The ``loc`` of a frozen scipy distribution."""
    try:
        _, loc, _ = dist.dist._parse_args(*dist.args, **dist.kwds)
    except Exception:  # noqa: BLE001 - unknown distribution object
        return float("nan")
    return float(loc)
