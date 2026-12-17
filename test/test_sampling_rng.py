"""Seeded, batched and constrained sampling."""

import numpy as np
import pandas as pd
import pytest

from jscip import (
    Constraint,
    ConstraintSamplingError,
    DerivedScalarParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
)


def make_bank(**kwargs):
    return ParameterBank(
        {
            "a": IndependentScalarParameter(0.5, is_sampled=True, range=(0, 1)),
            "b": IndependentScalarParameter(
                0.0, is_sampled=True, distribution={"kind": "normal"}
            ),
            "n": IndependentScalarParameter(2, is_sampled=True, range=(1, 4)),
            "v": IndependentVectorParameter(
                [0.5, 0.5], is_sampled=True, range=(0.0, 1.0)
            ),
            "s": DerivedScalarParameter("a + b"),
        },
        **kwargs,
    )


def test_same_seed_gives_same_samples():
    bank = make_bank(constraints=["a > b"])
    df1 = bank.sample(50, seed=123)
    df2 = bank.sample(50, seed=123)
    pd.testing.assert_frame_equal(df1.drop(columns="v"), df2.drop(columns="v"))
    assert np.array_equal(np.stack(df1["v"]), np.stack(df2["v"]))
    df3 = bank.sample(50, seed=124)
    assert not np.allclose(df1["a"], df3["a"])


def test_rng_generator_is_advanced():
    bank = make_bank(array_mode=True)
    rng = np.random.default_rng(7)
    x1 = bank.sample(5, rng=rng)
    x2 = bank.sample(5, rng=rng)
    assert x1.shape == (5, bank.dim) == (5, 5)
    assert not np.allclose(x1, x2)
    assert np.allclose(bank.sample(5, seed=7), x1)


def test_seed_and_rng_together_is_an_error():
    with pytest.raises(ValueError, match="either seed or rng"):
        make_bank().sample(seed=1, rng=np.random.default_rng(1))


def test_parameter_level_sampling_is_seeded():
    p = IndependentScalarParameter(0.5, is_sampled=True, range=(0, 1))
    assert np.array_equal(
        p.sample(10, rng=np.random.default_rng(3)),
        p.sample(10, rng=np.random.default_rng(3)),
    )


def test_int_parameter_samples_every_integer_in_range_inclusive():
    df = make_bank().sample(400, seed=0)
    assert pd.api.types.is_integer_dtype(df["n"])
    assert set(df["n"]) == {1, 2, 3, 4}


def test_constraints_hold_on_every_row():
    bank = make_bank(constraints=["a > b", lambda ps: ps["v"][0] < ps["v"][1]])
    df = bank.sample(200, seed=1)
    assert len(df) == 200
    assert (df["a"] > df["b"]).all()
    v = np.stack(df["v"])
    assert (v[:, 0] < v[:, 1]).all()
    assert np.allclose(df["s"], df["a"] + df["b"])


def test_vectorized_constraint_receives_a_dataframe():
    seen = []

    def check(frame):
        seen.append(type(frame))
        return frame["a"].to_numpy() < 0.5

    bank = make_bank(constraints=[Constraint(check, vectorized=True)])
    df = bank.sample(100, seed=2)
    assert (df["a"] < 0.5).all()
    assert seen and all(t is pd.DataFrame for t in seen)


def test_add_constraint_vectorized_flag():
    bank = make_bank()
    bank.add_constraint(lambda f: f["a"].to_numpy() > 0.9, vectorized=True)
    assert (bank.sample(20, seed=0)["a"] > 0.9).all()


def test_rejection_failure_reports_acceptance_rate():
    bank = make_bank(constraints=["a > 0.999"], max_attempts=10)
    with pytest.raises(ConstraintSamplingError, match="acceptance rate") as info:
        bank.sample(100, seed=0)
    err = info.value
    assert err.requested == 100
    assert err.drawn <= 10 * 100
    assert 0 <= err.acceptance_rate < 0.01
    assert isinstance(err, RuntimeError)


def test_rare_but_feasible_constraint_succeeds_in_batches():
    bank = make_bank(constraints=["a > 0.95"], max_attempts=100)
    df = bank.sample(500, seed=0)
    assert len(df) == 500 and (df["a"] > 0.95).all()


def test_tuple_size_in_array_mode():
    out = make_bank(array_mode=True).sample((2, 3), seed=0)
    assert out.shape == (2, 3, 5)


def test_single_sample_returns_parameter_set_with_native_types():
    ps = make_bank().sample(seed=0)
    assert isinstance(ps["n"], int)
    assert isinstance(ps["a"], float)
