"""Unit-cube transforms and space-filling designs."""

import numpy as np
import pandas as pd
import pytest

from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
)


def make_bank(**kwargs):
    return ParameterBank(
        {
            "g": IndependentScalarParameter(
                10.0, is_sampled=True, range=(1.0, 100.0), scale="log"
            ),
            "x": IndependentScalarParameter(0.0, is_sampled=True, range=(-2.0, 2.0)),
            "fixed": IndependentScalarParameter(5.0),
            "v": IndependentVectorParameter(
                [0.5, 0.5], is_sampled=True, range=([0.0, 0.0], [1.0, 2.0])
            ),
            "d": DerivedScalarParameter("g * x"),
        },
        **kwargs,
    )


def test_to_unit_respects_log_scale():
    bank = make_bank()
    u = bank.to_unit(np.array([10.0, 0.0, 0.25, 1.0]))
    assert np.allclose(u, [0.5, 0.5, 0.25, 0.5])


def test_unit_round_trip_1d_and_2d():
    bank = make_bank()
    x = bank.sample(20, seed=0)
    arr = bank.to_array(x)
    assert arr.shape == (20, bank.dim)
    u = bank.to_unit(arr)
    assert u.min() >= 0 and u.max() <= 1
    assert np.allclose(bank.from_unit(u), arr)
    assert np.allclose(bank.from_unit(u[3]), arr[3])
    assert np.allclose(bank.to_unit(x), u)  # DataFrame input


def test_to_unit_needs_finite_bounds():
    bank = ParameterBank(
        {
            "n": IndependentScalarParameter(
                0.0, is_sampled=True, distribution={"kind": "normal"}
            )
        }
    )
    with pytest.raises(ValueError, match="finite bounds.*'n'"):
        bank.to_unit(np.array([0.0]))


def test_from_unit_rounds_integers():
    bank = ParameterBank(
        {"k": IndependentScalarParameter(1, is_sampled=True, range=(0, 10))}
    )
    assert bank.from_unit(np.array([0.33])).tolist() == [3.0]


@pytest.mark.parametrize("method", ["sobol", "lhs", "halton"])
def test_qmc_designs_cover_bounds_and_are_seeded(method):
    bank = make_bank()
    df = bank.design(16, method=method, seed=1)
    assert isinstance(df, pd.DataFrame) and len(df) == 16
    assert list(df.columns) == bank.names
    assert df["g"].between(1, 100).all() and df["x"].between(-2, 2).all()
    assert (df["fixed"] == 5.0).all()
    assert np.allclose(df["d"], df["g"] * df["x"])
    again = bank.design(16, method=method, seed=1)
    assert np.allclose(df["x"], again["x"])


def test_lhs_hits_every_stratum_once():
    bank = make_bank(array_mode=True)
    u = bank.to_unit(bank.design(10, method="lhs", seed=0))
    for j in range(bank.dim):
        assert sorted(np.floor(u[:, j] * 10).astype(int)) == list(range(10))


def test_design_maps_through_the_prior():
    bank = ParameterBank(
        {
            "n": IndependentScalarParameter(
                0.0, is_sampled=True, distribution={"kind": "normal", "scale": 2.0}
            )
        },
        array_mode=True,
    )
    x = bank.design(256, method="sobol", seed=0)
    assert x.shape == (256, 1)
    assert np.isfinite(x).all()
    assert np.std(x) == pytest.approx(2.0, rel=0.1)


def test_grid_design():
    bank = ParameterBank(
        {
            "a": IndependentScalarParameter(1.0, is_sampled=True, range=(0.0, 1.0)),
            "b": IndependentScalarParameter(
                1.0, is_sampled=True, range=(1.0, 100.0), scale="log"
            ),
        },
        array_mode=True,
    )
    x = bank.design(3, method="grid")
    assert x.shape == (9, 2)
    assert sorted(set(x[:, 0])) == [0.0, 0.5, 1.0]
    assert np.allclose(sorted(set(x[:, 1])), [1.0, 10.0, 100.0])


def test_design_drops_infeasible_points():
    bank = make_bank(constraints=["x > 0"])
    df = bank.design(64, method="sobol", seed=0)
    assert 0 < len(df) < 64 and (df["x"] > 0).all()
    kept = bank.design(64, method="sobol", seed=0, drop_infeasible=False)
    assert len(kept) == 64


def test_design_rejects_mvnormal_vectors():
    bank = ParameterBank(
        {
            "v": IndependentVectorParameter(
                [0.0, 0.0], is_sampled=True, range=(-1, 1), distribution="mvnormal"
            )
        }
    )
    with pytest.raises(ValueError, match="mvnormal"):
        bank.design(8)


@pytest.mark.parametrize("array_mode", [False, True])
def test_design_with_no_feasible_point_is_an_empty_array(array_mode):
    bank = ParameterBank(
        {
            "a": IndependentScalarParameter(0.5, is_sampled=True, range=(0.0, 1.0)),
            "v": IndependentVectorParameter(
                [0.5, 0.5], is_sampled=True, range=(0.0, 1.0)
            ),
        },
        constraints=["a > 2"],
        array_mode=array_mode,
    )
    points = bank.design(4, seed=0)
    assert len(points) == 0
    assert bank.to_array(points).shape == (0, 3)


def test_from_unit_does_not_overflow_on_large_linear_values():
    bank = ParameterBank(
        {"R": IndependentScalarParameter(500.0, is_sampled=True, range=(100.0, 1e3))}
    )
    with np.errstate(all="raise"):
        np.testing.assert_allclose(bank.from_unit(np.array([0.5])), [550.0])
