"""Fixes for 0.3.0: install hints, tiny values in printouts, version."""

import subprocess
import sys

import numpy as np
import pytest

import jscip
from jscip import (
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
)

GIT = "git+https://github.com/jmrfox/jscip.git"

# ------------------------------------------------------------- install hints

# (blocked module, code that needs it, extra)
MISSING = [
    ("yaml", "ParameterBank.from_yaml('a: 1')", "yaml"),
    ("cma", "from jscip.adapters import cma; cma.minimize(bank, len)", "cma"),
    (
        "optuna",
        "from jscip.adapters import optuna as o; o.make_objective(bank, len)",
        "optuna",
    ),
    (
        "SALib",
        "from jscip.adapters import salib; salib.sample(bank, 'latin', 4)",
        "salib",
    ),
    ("pymoo", "import jscip.adapters.pymoo", "pymoo"),
    ("deap", "import jscip.adapters.deap", "deap"),
    ("bluepyopt", "import jscip.adapters.bluepyopt", "bluepyopt"),
    ("torch", "import jscip.adapters.sbi", "sbi"),
]


@pytest.mark.parametrize(("module", "code", "extra"), MISSING)
def test_a_missing_package_error_gives_an_install_command_that_works(
    module, code, extra
):
    script = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        f"        if name.split('.')[0] == {module!r}:\n"
        "            raise ImportError(name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "from jscip import IndependentScalarParameter as S, ParameterBank\n"
        "bank = ParameterBank({k: S(0.5, is_sampled=True, range=(0, 1)) for k in 'ab'})\n"
        f"try:\n    {code}\nexcept ImportError as e:\n    print(e)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert f'pip install "jscip[{extra}] @ {GIT}"' in out.stdout


# ------------------------------------------------------------- tiny values


def si_bank():
    return ParameterBank(
        {
            "g_leak": IndependentScalarParameter(
                1e-9, is_sampled=True, range=(1e-10, 1e-8), scale="log"
            ),
            "C_m": IndependentScalarParameter(2e-12),
            "n_seg": IndependentScalarParameter(3),
            "active": IndependentScalarParameter(True),
            "g_syn": IndependentVectorParameter([1e-9, 2.5e-10]),
        }
    )


def test_printing_a_parameter_set_shows_tiny_si_values():
    ps = si_bank().array_to_instance(np.array([1e-9]))
    text = repr(ps)
    assert "1e-09" in text
    assert "2e-12" in text
    assert "[1e-09, 2.5e-10]" in text
    assert "0.0" not in text
    assert str(ps) == text


def test_printing_a_parameter_set_keeps_ints_bools_and_plain_floats_readable():
    ps = si_bank().array_to_instance(np.array([1e-9]))
    ps["T_ms"] = 500.0
    lines = {line.split()[0]: line.split()[-1] for line in repr(ps).splitlines()[1:]}
    assert lines["n_seg"] == "3"
    assert lines["active"] == "True"
    assert lines["T_ms"] == "500.0"
    assert repr(ps).startswith("ParameterSet(g_leak")
    assert repr(ps).endswith("dtype: object)")


# ------------------------------------------------------------------ version


def test_version_is_0_3_0():
    assert jscip.__version__ == "0.3.0"
