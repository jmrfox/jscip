"""Regression tests for bugs fixed in 0.2.0.

Each test pins one bug from the wave-1 roadmap so it cannot come back.
"""

import numpy as np
import pandas as pd
import pytest

from jscip import (
    DerivedScalarParameter,
    DerivedVectorParameter,
    IndependentParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
    ParameterSet,
)


def test_add_parameter_refreshes_sampled_indices_and_dim():
    bank = ParameterBank(
        {"a": IndependentScalarParameter(0.5, is_sampled=True, range=(0, 1))}
    )
    bank.add_parameter(
        "b", IndependentScalarParameter(0.5, is_sampled=True, range=(0, 1))
    )
    assert bank.sampled == ["a", "b"]
    assert bank.sampled_indices == [0, 1]
    assert bank.dim == 2
    assert bank.sample(size=3, seed=0).shape[0] == 3


def test_add_parameter_accepts_derived_vector():
    bank = ParameterBank({"a": IndependentScalarParameter(1.0)})
    bank.add_parameter(
        "v",
        DerivedVectorParameter(lambda ps: np.array([ps["a"], 2 * ps["a"]]), (2,)),
    )
    assert np.allclose(bank.get_default_values()["v"], [1.0, 2.0])


def test_log_prob_accepts_list_of_parameter_sets():
    bank = ParameterBank(
        {"a": IndependentScalarParameter(0.5, is_sampled=True, range=(0, 2))}
    )
    lp = bank.log_prob([ParameterSet({"a": 0.5}), ParameterSet({"a": 3.0})])
    assert lp.shape == (2,)
    assert lp[0] == pytest.approx(np.log(0.5))
    assert lp[1] == -np.inf


def test_log_prob_uses_the_distribution_density():
    bank = ParameterBank(
        {
            "a": IndependentScalarParameter(
                0.0,
                is_sampled=True,
                distribution={"kind": "normal", "loc": 0.0, "scale": 2.0},
            )
        }
    )
    # Standard normal density with sigma=2 at x=1.
    expected = -0.5 * (1.0 / 2.0) ** 2 - np.log(2.0 * np.sqrt(2 * np.pi))
    assert bank.log_prob(ParameterSet({"a": 1.0})) == pytest.approx(expected)


def test_log_prob_checks_constraints_when_nothing_is_sampled():
    bank = ParameterBank(
        {"a": IndependentScalarParameter(1.0)},
        constraints=[lambda ps: ps["a"] > 5],
    )
    assert bank.log_prob(ParameterSet({"a": 1.0})) == -np.inf


def test_bounds_for_sampled_parameter_without_range_use_support():
    bank = ParameterBank(
        {
            "n": IndependentScalarParameter(
                0.0, is_sampled=True, distribution={"kind": "normal"}
            ),
            "e": IndependentScalarParameter(
                1.0, is_sampled=True, distribution={"kind": "expon"}
            ),
        }
    )
    assert np.array_equal(bank.lower_bounds, [-np.inf, 0.0])
    assert np.array_equal(bank.upper_bounds, [np.inf, np.inf])


def test_derived_parameter_can_depend_on_a_derived_parameter():
    # Declared in reverse dependency order on purpose.
    bank = ParameterBank(
        {
            "c": DerivedScalarParameter(lambda ps: ps["b"] + 1),
            "b": DerivedScalarParameter(lambda ps: ps["a"] * 2),
            "a": IndependentScalarParameter(0.5, is_sampled=True, range=(0, 1)),
        }
    )
    ps = bank.get_default_values()
    assert ps["b"] == pytest.approx(1.0)
    assert ps["c"] == pytest.approx(2.0)
    df = bank.sample(size=5, seed=1)
    assert np.allclose(df["c"], df["a"] * 2 + 1)


def test_derived_cycle_is_reported():
    bank = ParameterBank(
        {
            "x": DerivedScalarParameter(lambda ps: ps["y"]),
            "y": DerivedScalarParameter(lambda ps: ps["x"]),
        }
    )
    with pytest.raises(ValueError, match="derived"):
        bank.get_default_values()


def test_arrays_hold_only_sampled_values_regardless_of_array_mode():
    params = {
        "a": IndependentScalarParameter(0.5, is_sampled=True, range=(0, 1)),
        "fixed": IndependentScalarParameter(3.0),
        "v": IndependentVectorParameter([0.1, 0.2], is_sampled=True, range=(0.0, 1.0)),
        "d": DerivedScalarParameter(lambda ps: ps["a"] + ps["fixed"]),
    }
    for array_mode in (True, False):
        bank = ParameterBank(dict(params), array_mode=array_mode)
        ps = bank.array_to_instance(np.array([0.25, 0.3, 0.4]))
        assert ps["a"] == pytest.approx(0.25)
        assert np.allclose(ps["v"], [0.3, 0.4])
        assert ps["d"] == pytest.approx(3.25)
        lp = bank.log_prob(np.array([[0.25, 0.3, 0.4], [2.0, 0.3, 0.4]]))
        assert lp[0] == pytest.approx(0.0)
        assert lp[1] == -np.inf


def test_instances_to_dataframe_keeps_int_and_bool_dtypes():
    bank = ParameterBank(
        {
            "n": IndependentScalarParameter(3),
            "x": IndependentScalarParameter(0.5),
            "flag": IndependentScalarParameter(True),
        }
    )
    df = bank.instances_to_dataframe(
        [
            ParameterSet({"n": 3, "x": 0.5, "flag": True}),
            ParameterSet({"n": 4, "x": 1.5, "flag": False}),
        ]
    )
    assert pd.api.types.is_integer_dtype(df["n"])
    assert pd.api.types.is_float_dtype(df["x"])
    assert pd.api.types.is_bool_dtype(df["flag"])


def test_bernoulli_requires_a_bool_parameter():
    with pytest.raises(ValueError, match="bool"):
        IndependentScalarParameter(
            0.0, is_sampled=True, distribution={"kind": "bernoulli", "p": 0.5}
        )
    p = IndependentScalarParameter(
        True, is_sampled=True, distribution={"kind": "bernoulli", "p": 0.5}
    )
    draws = p.sample(size=50, rng=np.random.default_rng(0))
    assert draws.dtype == bool


def test_independent_parameter_shorthand_for_fixed_values():
    # This is how toric_spines_sim builds its bank.
    bank = ParameterBank(
        {"T_ms": IndependentParameter(500.0), "seed": IndependentParameter(0)}
    )
    assert bank.get_value("T_ms") == 500.0
    assert bank.get_value("seed") == 0
    bank["T_ms"].value = 100
    assert bank["T_ms"].value == 100
    assert isinstance(bank["T_ms"], IndependentScalarParameter)
    vec = IndependentParameter([1.0, 2.0])
    assert isinstance(vec, IndependentVectorParameter)
