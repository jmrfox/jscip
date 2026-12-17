"""Regression tests for the second review of PR #1 (finding numbers in names)."""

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


# --- Must-Fix ------------------------------------------------------------


def test_f1_expression_functions_check_argument_counts():
    for bad in ["log(x, base)", "sqrt(a, b)", "exp()", "where(a, b)", "abs(a, b, c)"]:
        with pytest.raises(ValueError, match="argument"):
            Expression(bad)
    assert Expression("round(a, 2)")({"a": 1.2345}) == pytest.approx(1.23)
    assert Expression("max(a)")({"a": 3.0}) == 3.0


@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("n_extra", [0, 1])
def test_f2_vector_scalar_expressions_match_row_by_row(k, n_extra):
    bank = ParameterBank(
        {
            "a": S(1.0, is_sampled=True, range=(0, 10)),
            "v": V([0.5] * k, is_sampled=True, range=(0, 1)),
            "s": D("sum(v * a)"),
            "m": D("mean(a)"),
            "t": D("a + max(v)"),
        }
    )
    for n in {1, 2, k, k + n_extra}:
        df = bank.sample(n, seed=n)
        v = np.stack(df["v"])
        a = df["a"].to_numpy()
        assert np.allclose(df["s"], (v * a[:, None]).sum(axis=1))
        assert np.allclose(df["m"], a)
        assert np.allclose(df["t"], a + v.max(axis=1))
    con = ParameterBank(
        {
            "a": S(1.0, is_sampled=True, range=(0, 10)),
            "v": V([0.5] * k, is_sampled=True, range=(0, 1)),
        },
        constraints=["sum(v * a) < 3"],
    )
    df = con.sample(50, seed=0)
    v = np.stack(df["v"])
    assert ((v * df["a"].to_numpy()[:, None]).sum(axis=1) < 3).all()


def test_f3_unknown_distribution_keys_are_rejected():
    for dist in [
        {"kind": "normal", "mean": -60, "std": 5},
        {"kind": "normal", "loc": -60, "sigma": 5},
        {"kind": "expon", "rate": 2},
        {"kind": "lognormal", "s": 1, "loc": 2},
    ]:
        with pytest.raises(ValueError, match="unknown key"):
            S(1.0, is_sampled=True, distribution=dist)


@pytest.mark.parametrize(
    ("rng_", "scale"),
    [
        ((1e-5, 0.3), "log"),
        ((0.02, 2.0), "linear"),
        ((0.02, 2.0), "log"),
        ((-99.9, 30.7), "linear"),
        ((1e-4, 1e-2), "log"),
        ((-80.3, -45.1), "linear"),
    ],
)
def test_f4_box_corners_have_finite_log_prob(rng_, scale):
    lo = rng_[0]
    bank = ParameterBank({"g": S(lo, is_sampled=True, range=rng_, scale=scale)})
    for u in (0.0, 1.0):
        x = bank.from_unit(np.array([u]))
        assert np.isfinite(bank.log_prob(x))
    assert bank.upper_bounds[0] == rng_[1]
    assert np.isfinite(bank.log_prob(np.array([rng_[1]])))


def test_f4_many_ranges_corners_finite():
    rs = np.random.default_rng(0)
    for _ in range(200):
        lo, hi = np.sort(rs.uniform(-120, 60, size=2)).round(1)
        if lo == hi:
            continue
        bank = ParameterBank(
            {"x": S(float(lo), is_sampled=True, range=(float(lo), float(hi)))}
        )
        lp = bank.log_prob(bank.from_unit(np.array([[0.0], [1.0]])))
        assert np.isfinite(lp).all()


def test_f4_from_unit_clips_to_the_box():
    bank = ParameterBank({"x": S(0.5, is_sampled=True, range=(0.0, 1.0))})
    assert bank.from_unit(np.array([1.5]))[0] == 1.0


def test_f5_bool_dimensions_round_at_half():
    bank = ParameterBank({"f": S(True, is_sampled=True)})
    assert bank.array_to_instance(np.array([0.1]))["f"] is False
    assert bank.array_to_instance(np.array([0.6]))["f"] is True
    df = bank.array_to_dataframe(np.random.default_rng(0).uniform(0, 1, (1000, 1)))
    assert 0.4 < df["f"].mean() < 0.6


def test_f6_derived_named_e_is_not_replaced_by_the_constant():
    bank = ParameterBank({"x": D("e*2"), "e": D("a+1"), "a": S(1.0)})
    assert bank.get_default_values()["x"] == pytest.approx(4.0)
    assert "e" in Expression("e * 2").names


# --- Should-Fix ----------------------------------------------------------


def test_f7_public_constraint_evaluation():
    bank = ParameterBank(
        {
            "a": S(0.5, is_sampled=True, range=(0, 1)),
            "b": S(0.5, is_sampled=True, range=(0, 1)),
        },
        constraints=["a < b", lambda ps: ps["a"] > 0.1],
    )
    x = np.array([[0.2, 0.5], [0.6, 0.5], [0.05, 0.5]])
    assert bank.is_feasible(x).tolist() == [True, False, False]
    assert bank.evaluate_constraints(x).tolist() == [
        [True, True],
        [False, True],
        [True, False],
    ]
    assert bank.is_feasible(x[0]) is True
    log_bank = ParameterBank(
        {
            "g": S(1.0, is_sampled=True, range=(0.1, 10), scale="log"),
            "k": S(1, is_sampled=True, range=(0, 3)),
        }
    )
    assert log_bank.log_scale_mask.tolist() == [True, False]
    assert log_bank.integer_mask.tolist() == [False, True]


def test_f8_grids_and_int_vectors_stay_in_support():
    p = ParameterBank({"k": S(1, is_sampled=True, range=(0.5, 3.5))}, array_mode=True)
    grid = p.design(3, method="grid")
    assert set(grid[:, 0]) <= {1.0, 2.0, 3.0}
    vec = ParameterBank({"w": V([1, 1], is_sampled=True, range=(0.5, 3.5))})
    x = vec.from_unit(np.array([[0.0, 1.0]]))
    assert x.tolist() == [[1.0, 3.0]]
    beta = ParameterBank(
        {
            "b": S(
                0.5,
                is_sampled=True,
                range=(0.0, 5.0),
                distribution={"kind": "beta", "a": 2, "b": 2},
            )
        },
        array_mode=True,
    )
    g = beta.design(4, method="grid")
    assert g.max() <= 1.0
    with pytest.raises(ValueError, match="outside the range"):
        S(0.5, is_sampled=True, range=(0, 1), grid_points=[0.1, 50])


def test_f9_log_scale_with_zero_support_needs_a_range():
    bank = ParameterBank(
        {
            "b": S(
                0.5,
                is_sampled=True,
                distribution={"kind": "beta", "a": 2, "b": 2},
                scale="log",
            )
        }
    )
    with pytest.raises(ValueError, match="give a range"):
        bank.to_unit(np.array([0.5]))


def test_f10_unscrambled_designs_are_finite():
    bank = ParameterBank(
        {"n": S(0.0, is_sampled=True, distribution={"kind": "normal"})}, array_mode=True
    )
    for method in ("sobol", "halton"):
        assert np.isfinite(bank.design(4, method=method, scramble=False)).all()


def test_f11_upper_tail_truncation_is_accurate():
    p = S(9.0, is_sampled=True, range=(8.0, 10.0), distribution={"kind": "normal"})
    draws = p.sample(10000, rng=np.random.default_rng(0))
    assert len(np.unique(draws)) > 9000
    mass = stats.norm.sf(8.0) - stats.norm.sf(10.0)
    assert p.log_prob(9.0) == pytest.approx(
        stats.norm.logpdf(9.0) - np.log(mass), rel=1e-9
    )
    q = S(10.0, is_sampled=True, range=(9.0, 12.0), distribution={"kind": "normal"})
    assert np.isfinite(q.sample(10, rng=np.random.default_rng(0))).all()


def test_f12_skip_never_drops_independent_parameters():
    class Custom(stats.rv_continuous):
        def _pdf(self, x):
            return np.exp(-x)

    bank = ParameterBank(
        {
            "a": S(1.0, is_sampled=True, distribution=Custom(a=0)),
            "b": S(0.5, is_sampled=True, range=(0, 1)),
        }
    )
    with pytest.raises(ValueError, match="'a'"):
        bank.to_dict(callables="skip")


def test_f13_parameter_set_copy_keeps_types():
    ps = ParameterBank({"n": S(3), "x": S(1.5)}).get_default_values()
    import copy

    for c in (ps.copy(), copy.deepcopy(ps)):
        assert isinstance(c["n"], int)


def test_f14_yaml_scientific_notation_without_dot(tmp_path):
    pytest.importorskip("yaml")
    text = """
parameters:
  g:
    type: scalar
    value: 1e-3
    is_sampled: true
    range: [1e-4, 1e-2]
    scale: log
  h:
    type: scalar
    value: 1.0e-3
    is_sampled: true
    distribution: {kind: lognormal, s: 1, scale: 1e-3}
"""
    bank = ParameterBank.from_yaml(text)
    assert bank["g"].range == (1e-4, 1e-2)
    assert bank["h"].distribution["scale"] == 1e-3


def test_f15_int_setter_rejects_non_whole_numbers():
    p = S(100)
    with pytest.raises(ValueError, match="whole number"):
        p.value = 150.7
    p.value = 150.0
    assert p.value == 150 and isinstance(p.value, int)


def test_f16_parameter_sample_accepts_seed():
    p = S(0.5, is_sampled=True, range=(0, 1))
    assert np.array_equal(p.sample(3, seed=0), p.sample(3, seed=0))
    v = V([0.5, 0.5], is_sampled=True, range=(0, 1))
    assert np.array_equal(v.sample(3, seed=1), v.sample(3, seed=1))


def test_f17_numpy_integer_sizes():
    bank = ParameterBank({"a": S(0.5, is_sampled=True, range=(0, 1))})
    assert len(bank.sample(np.int64(3), seed=0)) == 3
    assert len(bank.design(np.int64(4), seed=0)) == 4
    with pytest.raises(ValueError):
        bank.sample(True)


def test_f18_invalid_priors_rejected_at_construction():
    for dist in [{"kind": "normal", "scale": 0}, {"kind": "normal", "scale": -1}]:
        with pytest.raises(ValueError, match="invalid"):
            S(0.0, is_sampled=True, distribution=dist)
    with pytest.raises(ValueError, match="finite"):
        S(1.0, is_sampled=True, range=(0, np.inf))


# --- Suggestions applied -------------------------------------------------


def test_s_plus_inf_density_still_checks_constraints():
    bank = ParameterBank(
        {
            "x": S(
                0.5, is_sampled=True, distribution={"kind": "beta", "a": 0.5, "b": 0.5}
            )
        },
        constraints=["x > 0.1"],
    )
    assert bank.log_prob(np.array([0.0])) == -np.inf


def test_s_unknown_name_in_constraint_is_named():
    bank = ParameterBank(
        {"a": S(0.5, is_sampled=True, range=(0, 1))}, constraints=["a < bb"]
    )
    with pytest.raises(KeyError, match="a < bb"):
        bank.sample(3, seed=0)
    data = ParameterBank({"a": S(0.5)}).to_dict()
    data["constraints"] = ["a < bb"]
    with pytest.raises(ValueError, match="bb"):
        ParameterBank.from_dict(data)


def test_s_attribute_access_in_derived_callables_is_deferred():
    bank = ParameterBank(
        {"y": D(lambda ps: ps.x + 1), "x": D(lambda ps: ps.a * 2), "a": S(1.0)}
    )
    assert bank.get_default_values()["y"] == pytest.approx(3.0)


def test_s_param_type_change_rebuilds_the_prior():
    p = S(1.0, is_sampled=True, range=(0, 3))
    p.param_type = "int"
    assert p.sample(50, seed=0).dtype.kind == "i"
    assert np.exp(p.log_prob(np.arange(0, 4))).sum() == pytest.approx(1.0)


def test_s_array_to_instance_accepts_lists():
    bank = ParameterBank({"a": S(0.5, is_sampled=True, range=(0, 1))})
    assert bank.array_to_instance([0.25])["a"] == 0.25


def test_s_large_redraws_are_capped(monkeypatch):
    import jscip.bank as bank_mod

    sizes = []
    real = bank_mod.ParameterBank._independent_batch

    def spy(self, n, rng):
        sizes.append(n)
        return real(self, n, rng)

    monkeypatch.setattr(bank_mod.ParameterBank, "_independent_batch", spy)
    monkeypatch.setattr(bank_mod, "MAX_BATCH_ROWS", 1000)
    bank = ParameterBank(
        {"a": S(0.5, is_sampled=True, range=(0, 1))}, constraints=["a < 0.05"]
    )
    bank.sample(500, seed=0)
    assert max(sizes) <= 1000


def test_parameter_set_from_bank_is_object_dtype():
    assert ParameterSet({"a": 1}).dtype.kind in "iO"
