"""jscip: parameters for scientific models, with priors, sampling and designs."""

from importlib.metadata import PackageNotFoundError, version

from .bank import ConstraintSamplingError, ParameterBank
from .constraints import Constraint
from .expressions import Expression
from .parameter_set import ParameterSet
from .parameters import (
    DerivedParameter,
    DerivedScalarParameter,
    DerivedVectorParameter,
    IndependentParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
    Setting,
)

__all__ = [
    "Constraint",
    "ConstraintSamplingError",
    "DerivedParameter",
    "DerivedScalarParameter",
    "DerivedVectorParameter",
    "Expression",
    "IndependentParameter",
    "IndependentScalarParameter",
    "IndependentVectorParameter",
    "ParameterBank",
    "ParameterSet",
    "Setting",
]

try:
    __version__ = version("jscip")
except PackageNotFoundError:  # pragma: no cover - only when not installed
    __version__ = "0+unknown"  # pyproject.toml holds the version
