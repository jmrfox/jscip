"""Regression tests for issues found in review of the 0.2.0 rewrite."""

import json

import numpy as np
import pytest

from jscip import (
    DerivedParameter,
    DerivedScalarParameter,
    DerivedVectorParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
)

S = IndependentScalarParameter
V = IndependentVectorParameter
D = DerivedScalarParameter


def test_reductions_in_expressions_are_per_row():
    bank = ParameterBank(
        {
            "v": V([0.5, 0.5], is_sampled=True, range=(0, 1)),
            "s": D("sum(v)"),
            "n": D("norm(v)"),
        }
    )
    df = bank.sample(5, seed=1)
    v = np.stack(df["v"])
    assert np.allclose(df["s"], v.sum(axis=1))
    assert np.allclose(df["n"], np.linalg.norm(v, axis=1))
    con = ParameterBank(
        {"v": V([0.1, 0.1], is_sampled=True, range=(0, 1))},
        constraints=["sum(v) < 1"],
    )
    assert len(con.sample(200, seed=0)) == 200


def test_sample_zero_with_constraints():
    bank = ParameterBank(
        {"a": S(0.5, is_sampled=True, range=(0, 1))}, constraints=["a < 2"]
    )
    assert len(bank.sample(0, seed=0)) == 0


def test_parameter_names_shadow_constants():
    bank = ParameterBank({"pi": S(2.0), "e": S(5.0), "y": D("pi + e")})
    assert bank.get_default_values()["y"] == pytest.approx(7.0)


def test_discrete_prior_respects_non_integer_range():
    p = S(
        3, is_sampled=True, range=(2.5, 10), distribution={"kind": "poisson", "mu": 1.0}
    )
    s = p.sample(5000, rng=np.random.default_rng(0))
    assert s.min() >= 3
    assert np.exp(p.log_prob(np.arange(0, 11))).sum() == pytest.approx(1.0)
    q = S(1, is_sampled=True, range=(0.5, 3.5))
    assert set(q.sample(2000, rng=np.random.default_rng(0))) == {1, 2, 3}
    w = V([1, 1], is_sampled=True, range=(0.5, 2.5))
    assert set(np.unique(w.sample(2000, rng=np.random.default_rng(0)))) == {1, 2}


def test_log_prob_of_non_integer_for_int_or_bool_is_minus_inf():
    k = ParameterBank({"k": S(1, is_sampled=True, range=(0, 3))})
    assert k.log_prob(np.array([2.4])) == -np.inf
    assert k.log_prob(np.array([2.0])) == pytest.approx(np.log(0.25))
    f = ParameterBank({"f": S(True, is_sampled=True)})
    assert f.log_prob(np.array([0.3])) == -np.inf


def test_degenerate_range_for_sampled_parameter_is_rejected_clearly():
    with pytest.raises(ValueError, match="low < high"):
        S(1.0, is_sampled=True, range=(1.0, 1.0))
    with pytest.raises(ValueError, match="low < high"):
        V([1.0, 0.5], is_sampled=True, range=([1.0, 0.0], [1.0, 1.0]))
    assert S(1.0, range=(1.0, 1.0)).value == 1.0  # fine when fixed


def test_log_scale_stays_positive():
    with pytest.raises(ValueError, match="positive"):
        S(1.0, is_sampled=True, distribution={"kind": "normal"}, scale="log")
    p = S(1.0, scale="log")
    with pytest.raises(ValueError, match="positive"):
        p.value = -1.0


def test_bool_parameters_work_in_vectorized_expressions():
    bank = ParameterBank(
        {
            "f": S(True, is_sampled=True),
            "g": S(False, is_sampled=True),
            "x": D("f - g"),
            "y": D("-f"),
        }
    )
    df = bank.sample(20, seed=0)
    assert np.array_equal(df["x"], df["f"].astype(int) - df["g"].astype(int))


def test_derived_parameter_shorthand_with_positional_param_type():
    assert isinstance(DerivedParameter(lambda ps: 1, "int"), DerivedScalarParameter)
    vec = DerivedParameter(lambda ps: np.zeros(2), (2,))
    assert isinstance(vec, DerivedVectorParameter)


def test_bool_grid_points_without_range():
    p = S(True, is_sampled=True, grid_points=2)
    bank = ParameterBank({"f": p})
    assert sorted(ps["f"] for ps in bank.compute_hypergrid()) == [False, True]


def test_bad_configs_raise_value_error():
    with pytest.raises(ValueError):
        ParameterBank.from_dict({"parameters": {"x": {"type": "derived"}}})
    with pytest.raises(ValueError):
        ParameterBank.from_dict({"parameters": {"x": "oops"}})
    deep = {"parameters": {"x": {"type": "derived", "expression": "1" + "+1" * 100000}}}
    with pytest.raises(ValueError):
        ParameterBank.from_json(json.dumps(deep))


def test_missing_file_is_reported_as_missing():
    with pytest.raises(FileNotFoundError):
        ParameterBank.from_json("does_not_exist.json")
    with pytest.raises(FileNotFoundError):
        ParameterBank.from_yaml("does_not_exist.yaml")


def test_min_max_take_any_number_of_arguments():
    bank = ParameterBank(
        {"a": S(1.0), "b": S(5.0), "c": S(3.0), "m": D("max(a, b, c) - min(a, b, c)")}
    )
    assert bank.get_default_values()["m"] == pytest.approx(4.0)
