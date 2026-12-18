"""Saving and loading a ParameterBank as a dict, JSON or YAML.

The format is a plain dict::

    {
      "format": "jscip.ParameterBank",
      "version": 1,
      "parameters": {
        "g_Na": {"type": "scalar", "value": 0.12, "is_sampled": true,
                 "range": [0.01, 1.0], "scale": "log", ...},
        "ratio": {"type": "derived", "expression": "g_Na / g_K"}
      },
      "constraints": ["g_Na > g_K"],
      "texnames": {}, "array_mode": false, "max_attempts": 100
    }

What can be saved:

* independent scalar and vector parameters, with distributions given as
  config dicts or frozen ``scipy.stats`` distributions (saved by name and
  arguments);
* derived scalar parameters and constraints written as **expression
  strings**.

Python callables (derived parameters or constraints defined by a function)
cannot be saved. ``to_dict(callables="skip")`` leaves them out; re-attach
them with :meth:`~jscip.ParameterBank.add_parameter` and
:meth:`~jscip.ParameterBank.add_constraint` after loading.

Loading never calls ``eval``: expressions are checked and run by the
restricted interpreter in :mod:`jscip.expressions`, and distributions are
looked up by name in ``scipy.stats``. A config file can still describe a
very large grid or an expensive prior, so treat files from others with the
usual care.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ._install import install_hint
from .constraints import as_constraint
from .distributions import is_log_uniform
from .expressions import CONSTANTS, Expression
from .parameters import (
    DerivedScalarParameter,
    DerivedVectorParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
)

if TYPE_CHECKING:
    from .bank import ParameterBank

logger = logging.getLogger(__name__)

FORMAT = "jscip.ParameterBank"
VERSION = 1


def _plain(value: Any) -> Any:
    """Convert NumPy types inside ``value`` to plain Python types."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def bank_to_dict(bank: ParameterBank, callables: str = "error") -> dict[str, Any]:
    """See :meth:`ParameterBank.to_dict`."""
    if callables not in ("error", "skip"):
        raise ValueError("callables must be 'error' or 'skip'.")
    params: dict[str, Any] = {}
    skipped: list[str] = []
    for name, p in bank.parameters.items():
        try:
            params[name] = p.to_config()
        except ValueError as e:
            # Only derived callables may be skipped: dropping an independent
            # parameter would change the bank's dimension.
            if callables == "skip" and isinstance(
                p, (DerivedScalarParameter, DerivedVectorParameter)
            ):
                skipped.append(name)
                continue
            hint = (
                " Use to_dict(callables='skip') to leave it out."
                if isinstance(p, (DerivedScalarParameter, DerivedVectorParameter))
                else " Independent parameters cannot be skipped; describe its "
                "distribution with a config dict or a scipy.stats distribution."
            )
            raise ValueError(f"Cannot serialize parameter {name!r}: {e}{hint}") from e
    constraints: list[str] = []
    for i, c in enumerate(bank.constraints):
        expr = as_constraint(c).expression
        if expr is None:
            if callables == "skip":
                skipped.append(f"constraint #{i}")
                continue
            raise ValueError(
                f"Cannot serialize constraint #{i} ({c!r}): only expression "
                "strings can be saved. Use to_dict(callables='skip') to leave "
                "it out."
            )
        constraints.append(expr)
    if skipped:
        logger.warning(
            "to_dict(): left out callables %s; re-attach them after loading", skipped
        )
    out: dict[str, Any] = _plain(
        {
            "format": FORMAT,
            "version": VERSION,
            "parameters": params,
            "constraints": constraints,
            "texnames": {k: v for k, v in bank.texnames.items() if k in params},
            "array_mode": bank.array_mode,
            "max_attempts": bank.max_attempts,
        }
    )
    return out


def _param_from_config(name: str, cfg: dict[str, Any]) -> Any:
    if not isinstance(cfg, dict):
        raise ValueError(f"Parameter {name!r} must be described by a dict.")
    cfg = dict(cfg)
    kind = cfg.pop("type", None)
    try:
        if kind == "scalar":
            if cfg.get("scale") == "linear" and is_log_uniform(cfg.get("distribution")):
                # jscip 0.2.0 saved this for log-uniform priors by default.
                del cfg["scale"]
            return IndependentScalarParameter(**cfg)
        if kind == "vector":
            rng = cfg.get("range")
            if rng is not None:
                cfg["range"] = tuple(rng)
            for key in ("cov", "mean"):
                if cfg.get(key) is not None:
                    cfg[key] = np.asarray(cfg[key], dtype=float)
            return IndependentVectorParameter(**cfg)
        if kind == "derived":
            return DerivedScalarParameter(
                cfg["expression"], param_type=cfg.get("param_type")
            )
    except (TypeError, KeyError) as e:
        raise ValueError(f"Invalid config for parameter {name!r}: {e!r}") from e
    raise ValueError(
        f"Parameter {name!r} has unknown type {kind!r}; expected 'scalar', "
        "'vector' or 'derived'."
    )


def bank_from_dict(data: dict[str, Any]) -> ParameterBank:
    """See :meth:`ParameterBank.from_dict`."""
    from .bank import ParameterBank

    if not isinstance(data, dict):
        raise ValueError("Expected a dict describing a ParameterBank.")
    if data.get("format", FORMAT) != FORMAT:
        raise ValueError(
            f"Not a jscip ParameterBank config: format={data.get('format')!r}"
        )
    if int(data.get("version", VERSION)) > VERSION:
        raise ValueError(
            f"Config version {data['version']} is newer than this jscip supports "
            f"({VERSION}); upgrade jscip."
        )
    params = {
        name: _param_from_config(name, cfg)
        for name, cfg in (data.get("parameters") or {}).items()
    }
    constraints = list(data.get("constraints") or [])
    if not all(isinstance(c, str) for c in constraints):
        raise ValueError("Constraints in a config must be expression strings.")
    known = set(params) | set(CONSTANTS)
    expressions = [(f"constraint {c!r}", c) for c in constraints] + [
        (f"parameter {name!r}", p.expression)
        for name, p in params.items()
        if isinstance(p, DerivedScalarParameter) and p.expression is not None
    ]
    for label, source in expressions:
        unknown = sorted(set(Expression(source).names) - known)
        if unknown:
            raise ValueError(
                f"The {label} uses {unknown}, which are not parameters in the config."
            )
    return ParameterBank(
        params,
        constraints=constraints,
        array_mode=bool(data.get("array_mode", False)),
        texnames=data.get("texnames") or None,
        max_attempts=int(data.get("max_attempts", 100)),
    )


def _read_source(source: Any) -> str:
    """Return file contents for a path, or the text itself.

    A one-line string that does not start with ``{`` or ``[`` is a path, so a
    missing file raises ``FileNotFoundError``.
    """
    if isinstance(source, Path):
        return source.read_text(encoding="utf-8")
    if isinstance(source, str):
        text = source.strip()
        if "\n" in text or text.startswith(("{", "[")):
            return source
        return Path(text).read_text(encoding="utf-8")
    raise ValueError("Expected a string or a path.")


def _write(path: Any, text: str) -> None:
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")


def to_json(bank: ParameterBank, path: Any = None, callables: str = "error") -> str:
    """See :meth:`ParameterBank.to_json`."""
    text = json.dumps(bank_to_dict(bank, callables=callables), indent=2)
    _write(path, text)
    return text


def from_json(source: Any) -> ParameterBank:
    """See :meth:`ParameterBank.from_json`."""
    return bank_from_dict(json.loads(_read_source(source)))


def _yaml() -> Any:
    try:
        import yaml
    except ImportError as e:  # pragma: no cover - depends on environment
        raise ImportError(
            "YAML support needs PyYAML. Install it with: " + install_hint("yaml")
        ) from e
    return yaml


def to_yaml(bank: ParameterBank, path: Any = None, callables: str = "error") -> str:
    """See :meth:`ParameterBank.to_yaml`."""
    text = str(
        _yaml().safe_dump(bank_to_dict(bank, callables=callables), sort_keys=False)
    )
    _write(path, text)
    return text


def from_yaml(source: Any) -> ParameterBank:
    """See :meth:`ParameterBank.from_yaml`. Uses ``yaml.safe_load``."""
    return bank_from_dict(_yaml().load(_read_source(source), Loader=_loader()))


def _loader() -> Any:
    """``yaml.SafeLoader`` that also reads ``1e-3`` as a float.

    PyYAML follows YAML 1.1, where a float needs a dot (``1.0e-3``); YAML 1.2
    and hand-written configs often omit it.
    """
    import re

    yaml = _yaml()

    class Loader(yaml.SafeLoader):  # type: ignore[misc,name-defined]
        pass

    Loader.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(r"^[-+]?(?:[0-9][0-9_]*)(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"),
        list("-+0123456789"),
    )
    return Loader
