"""Prior distributions, truncation, log scale and log_prob."""

import numpy as np
import pytest
from scipy import integrate, stats

from jscip import (
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
    ParameterSet,
)


def bank_of(**params):
    return ParameterBank(params)


def test_truncated_normal_density_integrates_to_one():
    p = IndependentScalarParameter(
        0.0,
        is_sampled=True,
        range=(-1.0, 2.0),
        distribution={"kind": "normal", "loc": 0.0, "scale": 1.0},
    )
    total, _ = integrate.quad(lambda x: np.exp(p.log_prob(x)), -1.0, 2.0)
    assert total == pytest.approx(1.0, rel=1e-6)
    assert p.log_prob(2.5) == -np.inf
    draws = p.sample(2000, rng=np.random.default_rng(0))
    assert draws.min() >= -1.0 and draws.max() <= 2.0


def test_truncated_poisson_mass_sums_to_one():
    p = IndependentScalarParameter(
        3, is_sampled=True, range=(2, 6), distribution={"kind": "poisson", "mu": 3}
    )
    mass = np.exp(p.log_prob(np.arange(0, 10))).sum()
    assert mass == pytest.approx(1.0)
    draws = p.sample(500, rng=np.random.default_rng(1))
    assert draws.dtype.kind == "i"
    assert set(np.unique(draws)) <= {2, 3, 4, 5, 6}


def test_frozen_scipy_distribution_is_accepted():
    p = IndependentScalarParameter(1.0, is_sampled=True, distribution=stats.gamma(2.0))
    assert p.log_prob(1.0) == pytest.approx(stats.gamma(2.0).logpdf(1.0))


@pytest.mark.parametrize(
    ("value", "dist", "match"),
    [
        (1, {"kind": "normal"}, "continuous"),
        (1.0, {"kind": "poisson", "mu": 1}, "int parameter"),
        (1.0, {"kind": "lognormal"}, "'s'"),
        (1.0, {"kind": "nope"}, "Unknown distribution"),
    ],
)
def test_distribution_must_fit_the_parameter(value, dist, match):
    with pytest.raises(ValueError, match=match):
        IndependentScalarParameter(value, is_sampled=True, distribution=dist)


def test_log_prob_sums_parameters_and_respects_range():
    bank = bank_of(
        a=IndependentScalarParameter(0.5, is_sampled=True, range=(0.0, 4.0)),
        b=IndependentScalarParameter(
            0.0, is_sampled=True, distribution={"kind": "normal"}
        ),
        fixed=IndependentScalarParameter(10.0),
    )
    lp = bank.log_prob(ParameterSet({"a": 1.0, "b": 0.0, "fixed": 10.0}))
    assert lp == pytest.approx(-np.log(4.0) + stats.norm.logpdf(0.0))


def test_log_prob_is_vectorized_over_2d_arrays():
    bank = bank_of(
        a=IndependentScalarParameter(0.5, is_sampled=True, range=(0.0, 2.0)),
        v=IndependentVectorParameter([0.5, 0.5], is_sampled=True, range=(0.0, 1.0)),
    )
    x = np.array([[1.0, 0.2, 0.3], [3.0, 0.2, 0.3], [1.0, 0.2, 1.5]])
    lp = bank.log_prob(x)
    assert lp.shape == (3,)
    assert lp[0] == pytest.approx(-np.log(2.0))
    assert np.isneginf(lp[1:]).all()
    assert bank.log_prob(x[0]) == pytest.approx(lp[0])


def test_log_prob_of_dataframe_matches_rows():
    bank = bank_of(
        a=IndependentScalarParameter(
            0.0, is_sampled=True, distribution={"kind": "normal"}
        ),
    )
    df = bank.sample(10, seed=0)
    assert np.allclose(bank.log_prob(df), stats.norm.logpdf(df["a"]))


def test_log_scale_default_prior_is_log_uniform():
    p = IndependentScalarParameter(
        1e-2, is_sampled=True, range=(1e-4, 1.0), scale="log"
    )
    draws = p.sample(20000, rng=np.random.default_rng(0))
    # A log-uniform prior puts half its mass below the geometric mean.
    assert np.median(draws) == pytest.approx(1e-2, rel=0.1)
    assert p.log_prob(1e-2) == pytest.approx(stats.loguniform(1e-4, 1.0).logpdf(1e-2))


def test_log_scale_needs_positive_values():
    with pytest.raises(ValueError, match="positive"):
        IndependentScalarParameter(1.0, is_sampled=True, range=(0.0, 2.0), scale="log")


def test_mvnormal_is_truncated_not_clipped():
    v = IndependentVectorParameter(
        [0.0, 0.0], is_sampled=True, range=(-0.5, 0.5), distribution="mvnormal"
    )
    draws = v.sample(2000, rng=np.random.default_rng(0))
    assert draws.min() >= -0.5 and draws.max() <= 0.5
    # Clipping would pile draws up exactly on the bounds.
    assert np.mean(np.isclose(np.abs(draws), 0.5)) < 0.01
    lp = v.log_prob(np.array([[0.0, 0.0], [0.9, 0.0]]))
    assert np.isfinite(lp[0]) and lp[1] == -np.inf
    assert lp[0] > stats.multivariate_normal(np.zeros(2)).logpdf([0.0, 0.0])
