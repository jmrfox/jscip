"""Regression tests for the third review of PR #1 (round-2 finding numbers).

Several use SI-unit neuron values: conductances of 1e-9 to 1e-3 S and
membrane capacitances around 1e-12 F.
"""

from decimal import Decimal

import numpy as np
import pytest
from scipy import stats

from jscip import (
    DerivedScalarParameter,
    Expression,
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
    ParameterSet,
)

S = IndependentScalarParameter
V = IndependentVectorParameter
D = DerivedScalarParameter


# --- Must-Fix 1: bound snapping at tiny SI-scale values -------------------


def test_r1_uniform_config_inside_a_tiny_range_keeps_its_bounds():
    p = S(
        2e-10,
        is_sampled=True,
        range=(0.0, 1e-9),
        distribution={"kind": "uniform", "low": 1e-10, "high": 4e-10},
    )
    assert p.bounds == (1e-10, 4e-10)
    draws = p.sample(2000, seed=0)
    assert draws.min() >= 1e-10 and draws.max() <= 4e-10


def test_r1_loguniform_density_in_picofarads():
    p = S(
        2e-10,
        is_sampled=True,
        range=(1e-12, 1e-9),
        distribution={"kind": "loguniform", "low": 1e-11, "high": 1e-10},
    )
    assert p.bounds == (1e-11, 1e-10)
    expected = -np.log(2e-11) - np.log(np.log(1e-10) - np.log(1e-11))
    assert p.log_prob(2e-11) == pytest.approx(expected, rel=1e-12)


def test_r1_scaled_beta_on_a_nanosiemens_range_is_truncated():
    p = S(
        5e-10,
        is_sampled=True,
        range=(4e-10, 6e-10),
        distribution=stats.beta(2, 2, scale=1e-9),
    )
    draws = p.sample(2000, seed=0)
    assert draws.min() >= 4e-10 and draws.max() <= 6e-10
    assert np.isfinite(p.log_prob(draws)).all()


@pytest.mark.parametrize(
    ("name", "lo", "hi"),
    [
        ("gNa_S", 1e-9, 1e-3),  # sodium conductance
        ("gK_S", 5e-9, 2e-4),
        ("gL_S", 1e-10, 1e-8),  # leak
        ("cm_F", 0.5e-12, 2e-12),  # membrane capacitance
        ("syn_S", 1e-12, 1e-9),
    ],
)
@pytest.mark.parametrize("scale", ["linear", "log"])
def test_r1_si_unit_ranges_have_exact_bounds_and_finite_corners(name, lo, hi, scale):
    bank = ParameterBank({name: S(lo, is_sampled=True, range=(lo, hi), scale=scale)})
    assert (bank.lower_bounds[0], bank.upper_bounds[0]) == (lo, hi)
    corners = bank.from_unit(np.array([[0.0], [1.0]]))
    assert corners[:, 0].tolist() == [lo, hi]
    assert np.isfinite(bank.log_prob(corners)).all()
    draws = bank.sample(500, seed=1)[name]
    assert draws.min() >= lo and draws.max() <= hi


# --- Must-Fix 2: shifted loguniform ---------------------------------------


@pytest.mark.parametrize("loc", [5.0, -2.0])
def test_r2_shifted_loguniform_matches_scipy(loc):
    dist = stats.loguniform(1, 10, loc=loc)
    p = S(loc + 3.0, is_sampled=True, distribution=dist)
    x = loc + np.array([1.5, 3.0, 8.0])
    assert np.allclose(p.log_prob(x), dist.logpdf(x))
    draws = p.sample(20000, seed=0)
    assert np.isfinite(draws).all()
    assert draws.mean() == pytest.approx(dist.mean(), rel=0.02)


# --- Should-Fix 3: compute() with reductions ------------------------------


@pytest.mark.parametrize("ptype", [None, "float", "int"])
def test_r3_compute_with_a_reduction_returns_a_number(ptype):
    ps = ParameterSet({"v": np.array([1.0, 2.0, 3.0]), "a": 1.0}, dtype=object)
    d = D("sum(v * a)", param_type=ptype)
    out = d.compute(ps)
    assert np.ndim(out) == 0 and out == 6
    assert np.ndim(Expression("sum(v)")({"v": np.array([1.0, 2.0])})) == 0
    assert Expression("a + max(v)")({"a": 1.0, "v": np.array([1.0, 4.0])}) == 5.0


def test_r3_compute_matches_the_batch_result():
    bank = ParameterBank(
        {
            "a": S(1.0, is_sampled=True, range=(0, 2)),
            "v": V([0.5, 0.5, 0.5], is_sampled=True, range=(0, 1)),
            "s": D("sum(v * a) + norm(v)"),
        }
    )
    sets = bank.sample(5, seed=0)
    df = bank.instances_to_dataframe(sets) if isinstance(sets, list) else sets
    for _, row in df.iterrows():
        ps = ParameterSet({"a": row["a"], "v": np.asarray(row["v"])}, dtype=object)
        assert bank["s"].compute(ps) == pytest.approx(row["s"])


# --- Should-Fix 4: log grids end exactly on the bounds --------------------


def test_r4_log_grid_endpoints_are_inside_the_box():
    rs = np.random.default_rng(0)
    for _ in range(60):
        lo = 10 ** rs.uniform(-12, -3)
        hi = lo * 10 ** rs.uniform(0.5, 6)
        bank = ParameterBank(
            {
                "g": S(lo, is_sampled=True, range=(lo, hi), scale="log"),
                "w": V([lo, lo], is_sampled=True, range=(lo, hi), scale="log"),
            },
            array_mode=True,
        )
        grid = bank.design(5, method="grid")
        assert grid.min() >= lo and grid.max() <= hi
        assert np.isfinite(bank.log_prob(grid)).all()
    bank = ParameterBank(
        {"g": S(1e-5, is_sampled=True, range=(1e-5, 5.0), scale="log")},
        array_mode=True,
    )
    assert bank.design(5, method="grid")[:, 0].max() == 5.0


# --- Should-Fix 5: unscrambled designs for priors starting at 0 -----------


@pytest.mark.parametrize(
    "dist",
    [
        {"kind": "lognormal", "s": 1.0, "scale": 1e-9},
        {"kind": "gamma", "a": 0.5, "scale": 1e-6},
        {"kind": "expon", "scale": 1e-3},
    ],
)
@pytest.mark.parametrize("method", ["sobol", "halton"])
def test_r5_unscrambled_designs_avoid_zero_density_edges(dist, method):
    bank = ParameterBank(
        {"g": S(1e-6, is_sampled=True, distribution=dist)}, array_mode=True
    )
    x = bank.design(8, method=method, scramble=False)
    assert (x > 0).all()
    assert np.isfinite(bank.log_prob(x)).all()


def test_r5_uniform_designs_still_reach_the_box_edge():
    bank = ParameterBank({"x": S(0.5, is_sampled=True, range=(0, 1))}, array_mode=True)
    assert bank.design(8, method="sobol", scramble=False).min() == 0.0


# --- Should-Fix 6: vectors with an infinite range -------------------------


def test_r6_sampled_vectors_need_a_finite_range():
    with pytest.raises(ValueError, match="finite"):
        V([1.0], is_sampled=True, range=(0, np.inf))
    with pytest.raises(ValueError, match="finite"):
        V([1.0], is_sampled=True, range=(-np.inf, 1.0))


# --- Should-Fix 7 and suggestions on int conversions -----------------------


def test_r7_constructor_truncates_as_documented():
    assert S(1.7, param_type="int").value == 1
    text = " ".join(open("CHANGELOG.md", encoding="utf-8").read().split())
    assert "Constructors still round" not in text


@pytest.mark.parametrize("bad", [np.array(150.7), Decimal("150.7"), np.float32(1.5)])
def test_s_int_setter_rejects_every_fractional_numeric(bad):
    p = S(100)
    with pytest.raises(ValueError, match="whole number"):
        p.value = bad


def test_s_param_type_to_int_refuses_fractions():
    p = S(1.7)
    with pytest.raises(ValueError, match="whole number"):
        p.param_type = "int"
    assert p.param_type == "float" and p.value == 1.7
    q = S(2.0)
    q.param_type = "int"
    assert q.value == 2 and isinstance(q.value, int)


def test_s_vector_param_type_change_retypes_the_value():
    v = V([1.0, 2.0])
    v.param_type = "int"
    assert v.value.dtype.kind == "i" and v.value.tolist() == [1, 2]
    w = V([1.5, 2.5])
    with pytest.raises(ValueError, match="whole number"):
        w.param_type = "int"
    assert w.value.tolist() == [1.5, 2.5]


def test_s_round_digits_must_be_a_literal():
    with pytest.raises(ValueError, match="literal"):
        Expression("round(a, i)")
    assert Expression("round(a, 1)")({"a": 1.26}) == pytest.approx(1.3)
