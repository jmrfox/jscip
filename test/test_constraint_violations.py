"""ParameterBank.constraint_violations: how far each constraint is from holding."""

import numpy as np
import pandas as pd
import pytest

from jscip import (
    Constraint,
    DerivedScalarParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
)


def make_bank(*constraints, **extra):
    return ParameterBank(
        {
            "a": IndependentScalarParameter(1.0, is_sampled=True, range=(0.0, 10.0)),
            "b": IndependentScalarParameter(1.0, is_sampled=True, range=(0.0, 10.0)),
            **extra,
        },
        constraints=list(constraints),
    )


@pytest.mark.parametrize(
    ("expression", "at_3_5", "at_5_3"),
    [
        ("a < b", -2.0, 2.0),
        ("a <= b", -2.0, 2.0),
        ("a > b", 2.0, -2.0),
        ("a >= b", 2.0, -2.0),
        ("a == b", 2.0, 2.0),
        ("a != b", 0.0, 0.0),
        # Chains and "and" take the worst amount, "or" the best.
        ("1 < a < b", -2.0, 2.0),
        ("a < b and b < 4", 1.0, 2.0),
        ("a < b or b < 2", -2.0, 1.0),
        # "not" flips the comparison (and swaps and/or).
        ("not a < b", 2.0, -2.0),
        ("not (a < b or b < 2)", 2.0, -1.0),
        ("not 1 < a < b", 2.0, -2.0),
        # No amount available: 1 when violated, 0 when satisfied.
        ("where(a < b, 1, 0)", 0.0, 1.0),
    ],
)
def test_expression_amounts(expression, at_3_5, at_5_3):
    bank = make_bank(expression)
    got = bank.constraint_violations(np.array([[3.0, 5.0], [5.0, 3.0]]))
    np.testing.assert_allclose(got, [[at_3_5], [at_5_3]])


def test_amounts_keep_si_scale_and_use_derived_and_vector_parameters():
    bank = ParameterBank(
        {
            "g_Na": IndependentScalarParameter(
                1e-9, is_sampled=True, range=(1e-12, 1e-6), scale="log"
            ),
            "g_K": IndependentScalarParameter(
                1e-9, is_sampled=True, range=(1e-12, 1e-6), scale="log"
            ),
            "w": IndependentVectorParameter(
                np.array([0.2, 0.3]), is_sampled=True, range=(0.0, 1.0)
            ),
            "ratio": DerivedScalarParameter("g_Na / g_K"),
        },
        constraints=["g_K < g_Na", "ratio >= 3", "sum(w) <= 1"],
    )
    x = np.array([[2e-12, 5e-12, 0.9, 0.6], [8e-12, 2e-12, 0.1, 0.2]])
    got = bank.constraint_violations(x)
    np.testing.assert_allclose(got, [[3e-12, 2.6, 0.5], [-6e-12, -1.0, -0.7]])


def test_callables_give_one_or_zero():
    bank = make_bank(
        lambda ps: bool(ps["a"] < ps["b"]),
        Constraint(lambda df: df["a"] < df["b"], vectorized=True),
        Constraint("a < b"),
    )
    got = bank.constraint_violations(np.array([[3.0, 5.0], [5.0, 3.0]]))
    np.testing.assert_allclose(got, [[0.0, 0.0, -2.0], [1.0, 1.0, 2.0]])


def test_strict_inequality_at_equality_is_still_a_violation():
    bank = make_bank("a < b", "a <= b", "not a < b")
    got = bank.constraint_violations(np.array([2.0, 2.0]))
    assert got[0] > 0  # 2 < 2 is False
    assert got[0] < 1e-100
    assert got[1] <= 0 and got[2] <= 0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_undefined_amounts_count_as_violated():
    bank = make_bank("log(a - b) > 0")  # NaN when a < b
    got = bank.constraint_violations(np.array([3.0, 5.0]))
    assert got[0] == np.inf


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_or_uses_the_branch_whose_amount_is_defined():
    bank = make_bank("a < 1 or log(a - b) > 0")  # the log is NaN when a < b
    got = bank.constraint_violations(np.array([[3.0, 5.0], [1.5, 5.0]]))
    np.testing.assert_allclose(got, [[2.0], [0.5]])


def test_comparing_two_conditions():
    bank = make_bank("(1 < 2) == True", "(a < b) == (b < 4)", "True == False")
    got = bank.constraint_violations(np.array([3.0, 5.0]))
    np.testing.assert_allclose(got, [0.0, 1.0, 1.0])


def test_sign_always_agrees_with_evaluate_constraints():
    bank = make_bank(
        "a < b",
        "a * b >= 9 and a + b <= 8",
        "not (a < 2 or 3 < b < 6)",
        "a < b if b > 5 else a > b",
        "floor(a) == floor(b)",
        "a",
        "n < 3 or flag",
        "not flag",
        n=IndependentScalarParameter(2, is_sampled=True, range=(0, 5)),
        flag=IndependentScalarParameter(True, is_sampled=True, range=(False, True)),
    )
    # A coarse lattice, so many rows sit exactly on a boundary.
    x = bank.lower_bounds + np.round(
        np.random.default_rng(0).uniform(size=(3000, 4))
        * (bank.upper_bounds - bank.lower_bounds)
    )
    ok = bank.evaluate_constraints(x)
    assert ok.any(axis=0).all() and (~ok).any(axis=0).all()
    np.testing.assert_array_equal(bank.constraint_violations(x) <= 0, ok)


def test_shapes_for_each_input_kind():
    bank = make_bank("a < b", "a > 1")
    df = bank.array_to_dataframe(np.array([[3.0, 5.0], [5.0, 3.0]]))
    assert isinstance(df, pd.DataFrame)
    assert bank.constraint_violations(df).shape == (2, 2)
    assert bank.constraint_violations(np.array([3.0, 5.0])).shape == (2,)
    ps = bank.array_to_instance(np.array([3.0, 5.0]))
    np.testing.assert_allclose(bank.constraint_violations(ps), [-2.0, -2.0])
    assert bank.constraint_violations(np.empty((0, 2))).shape == (0, 2)
    assert make_bank().constraint_violations(np.ones((4, 2))).shape == (4, 0)
