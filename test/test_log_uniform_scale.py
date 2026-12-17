"""A log-uniform prior makes a parameter log-scaled, however it is spelled."""

import json

import numpy as np
import pytest
from scipy import stats

from jscip import (
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
)

LOW, HIGH = 1e-9, 1e-3  # siemens

SPELLINGS = {
    "range": {"kind": "loguniform"},
    "low_high": {"kind": "loguniform", "low": LOW, "high": HIGH},
    "scipy_dict": {"kind": "scipy", "name": "loguniform", "args": [LOW, HIGH]},
    "frozen": stats.loguniform(LOW, HIGH),
    "reciprocal": stats.reciprocal(LOW, HIGH),
    "scaled": stats.loguniform(1.0, HIGH / LOW, scale=LOW),
}


def param(distribution=None, **kwargs):
    kwargs.setdefault("range", (LOW, HIGH))
    return IndependentScalarParameter(
        1e-6, is_sampled=True, distribution=distribution, **kwargs
    )


def bank_of(p):
    return ParameterBank({"g": p})


@pytest.mark.parametrize("dist", SPELLINGS.values(), ids=SPELLINGS)
def test_every_spelling_behaves_like_scale_log(dist):
    bank, reference = bank_of(param(dist)), bank_of(param(scale="log"))
    assert bank["g"].scale == "log"
    assert bank.log_scale_mask.tolist() == [True]
    # The middle of the unit cube is the geometric mean, and maps back.
    assert bank.from_unit(np.array([0.5]))[0] == pytest.approx(1e-6)
    x = bank.sample(50, seed=0)
    np.testing.assert_allclose(bank.from_unit(bank.to_unit(x)), bank.to_array(x))
    # The prior is the same one; only the working scale was missing.
    ref = reference.sample(50, seed=0)
    np.testing.assert_allclose(x["g"], ref["g"])
    np.testing.assert_allclose(bank.log_prob(x), reference.log_prob(x))
    grid = bank.design(4, method="grid")["g"]
    np.testing.assert_allclose(grid, [1e-9, 1e-7, 1e-5, 1e-3])


@pytest.mark.parametrize("dist", SPELLINGS.values(), ids=SPELLINGS)
def test_scale_survives_copy_and_json(dist):
    bank = bank_of(param(dist))
    for again in (bank.copy(), ParameterBank.from_json(bank.to_json())):
        assert again["g"].scale == "log"
        x = bank.sample(5, seed=0)
        np.testing.assert_array_equal(again.to_unit(x), bank.to_unit(x))


@pytest.mark.parametrize("dist", SPELLINGS.values(), ids=SPELLINGS)
def test_explicit_linear_scale_is_refused(dist):
    with pytest.raises(ValueError, match="log-uniform"):
        param(dist, scale="linear")


def test_files_saved_by_0_2_0_load_with_the_log_scale():
    # 0.2.0 wrote "linear" for every log-uniform parameter left at the default.
    config = json.loads(bank_of(param({"kind": "loguniform"})).to_json())
    config["parameters"]["g"]["scale"] = "linear"
    assert ParameterBank.from_dict(config)["g"].scale == "log"
    assert config["parameters"]["g"]["scale"] == "linear"  # input left alone


def test_other_priors_keep_the_linear_default():
    assert param().scale == "linear"
    assert param({"kind": "lognormal", "s": 1.0, "scale": 1e-6}).scale == "linear"
    # Shifted, so it is not flat in log(x).
    shifted = stats.loguniform(1.0, 10.0, loc=5.0)
    p = IndependentScalarParameter(7.0, is_sampled=True, distribution=shifted)
    assert p.scale == "linear"
    assert param(scale="linear").scale == "linear"


def test_range_may_reach_zero_when_the_prior_does_not():
    p = param(SPELLINGS["low_high"], range=(0.0, 1.0), grid_points=3)
    assert p.bounds == pytest.approx((LOW, HIGH))
    bank = bank_of(p)
    np.testing.assert_allclose(bank.to_unit(np.array([1e-6])), [0.5])
    grid = [ps["g"] for ps in bank.compute_hypergrid()]
    np.testing.assert_allclose(grid, [1e-9, 1e-6, 1e-3])


def test_grid_scale_can_still_be_linear():
    p = param({"kind": "loguniform"}, grid_points=3, grid_scale="linear")
    grid = [ps["g"] for ps in bank_of(p).compute_hypergrid()]
    np.testing.assert_allclose(grid, [LOW, (LOW + HIGH) / 2, HIGH])


def test_fixed_parameters_are_left_alone():
    p = IndependentScalarParameter(0.0, distribution={"kind": "loguniform"})
    assert p.scale == "linear"


def test_vectors_point_to_scale_log():
    with pytest.raises(ValueError, match="scale='log'"):
        IndependentVectorParameter(
            [1e-6], is_sampled=True, range=(LOW, HIGH), distribution="loguniform"
        )
