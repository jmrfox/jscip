"""Serialization and safe expressions."""

import json

import numpy as np
import pytest
from scipy import stats

from jscip import (
    DerivedScalarParameter,
    Expression,
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
)


def make_bank():
    return ParameterBank(
        {
            "g_Na": IndependentScalarParameter(
                0.12, is_sampled=True, range=(0.01, 1.0), scale="log"
            ),
            "g_K": IndependentScalarParameter(
                0.036,
                is_sampled=True,
                range=(0.0, 0.2),
                distribution={"kind": "normal", "loc": 0.04, "scale": 0.02},
            ),
            "tau": IndependentScalarParameter(
                2.0, is_sampled=True, distribution=stats.gamma(2.0)
            ),
            "n": IndependentScalarParameter(3, is_sampled=True, range=(1, 5)),
            "on": IndependentScalarParameter(True),
            "w": IndependentVectorParameter(
                [0.1, 0.2], is_sampled=True, range=(0.0, 1.0)
            ),
            "ratio": DerivedScalarParameter("g_Na / g_K"),
        },
        constraints=["g_Na > g_K"],
        texnames={"g_Na": r"$g_{Na}$"},
    )


def test_dict_round_trip_reproduces_samples():
    bank = make_bank()
    data = bank.to_dict()
    json.dumps(data)  # plain JSON types only
    again = ParameterBank.from_dict(data)
    assert again.names == bank.names
    assert again.texnames == bank.texnames
    a, b = bank.sample(30, seed=5), again.sample(30, seed=5)
    for col in ["g_Na", "g_K", "tau", "n", "on", "ratio"]:
        assert np.allclose(a[col].astype(float), b[col].astype(float))


def test_json_round_trip_via_file(tmp_path):
    bank = make_bank()
    path = tmp_path / "bank.json"
    bank.to_json(path)
    again = ParameterBank.from_json(path)
    assert again.to_dict() == bank.to_dict()
    assert ParameterBank.from_json(bank.to_json()).to_dict() == bank.to_dict()


def test_yaml_round_trip(tmp_path):
    pytest.importorskip("yaml")
    bank = make_bank()
    text = bank.to_yaml(tmp_path / "bank.yaml")
    assert "g_Na" in text
    assert ParameterBank.from_yaml(tmp_path / "bank.yaml").to_dict() == bank.to_dict()


def test_callables_must_be_skipped_explicitly(caplog):
    bank = make_bank()
    bank.add_parameter("f", DerivedScalarParameter(lambda ps: ps["n"] * 2))
    bank.add_constraint(lambda ps: ps["n"] < 5)
    with pytest.raises(ValueError, match="callables='skip'"):
        bank.to_dict()
    data = bank.to_dict(callables="skip")
    assert "f" not in data["parameters"]
    assert data["constraints"] == ["g_Na > g_K"]
    assert "re-attach" in caplog.text


def test_loading_rejects_code_in_expressions():
    data = make_bank().to_dict()
    data["constraints"] = ["__import__('os').system('echo hi')"]
    with pytest.raises(ValueError, match="functions may be called"):
        ParameterBank.from_dict(data)
    data["constraints"] = ["g_Na.__class__"]
    with pytest.raises(ValueError, match="not allowed"):
        ParameterBank.from_dict(data)


@pytest.mark.parametrize(
    ("source", "values", "expected"),
    [
        ("a * b + 1", {"a": 2.0, "b": 3.0}, 7.0),
        ("log10(a) if a > 1 else -a", {"a": 100.0}, 2.0),
        ("max(a, b) ** 2", {"a": 2.0, "b": 3.0}, 9.0),
        ("1 < a <= 2 and not b", {"a": 2.0, "b": False}, True),
        ("pi * a", {"a": 1.0}, np.pi),
    ],
)
def test_expression_values(source, values, expected):
    assert Expression(source)(values) == pytest.approx(expected)


def test_expression_is_vectorized_and_lists_names():
    e = Expression("a / b")
    assert e.names == ["a", "b"]
    assert np.allclose(
        e({"a": np.array([1.0, 4.0]), "b": np.array([2.0, 2.0])}), [0.5, 2.0]
    )


@pytest.mark.parametrize(
    "source", ["a[0]", "lambda: 1", "[a for a in b]", "open('x')", "'text'", "a.b"]
)
def test_expression_rejects_unsafe_syntax(source):
    with pytest.raises(ValueError):
        Expression(source)


def test_huge_powers_overflow_instead_of_hanging():
    with pytest.raises(OverflowError):
        Expression("9 ** 9 ** 9")({})
