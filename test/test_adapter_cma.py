"""Tests for the CMA-ES adapter (jscip.adapters.cma)."""

from __future__ import annotations

import builtins
import pickle

import numpy as np
import pandas as pd
import pytest

from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
)

pytest.importorskip("cma")

from jscip.adapters.cma import BankCMA, cma_options, minimize  # noqa: E402

G_NA, G_K = 2e-7, 5e-9  # the optimum used below, in siemens


def neuron_bank(constraints=None) -> ParameterBank:
    """Conductances in siemens spanning decades, plus a linear voltage."""
    return ParameterBank(
        {
            "g_Na": IndependentScalarParameter(
                1e-8, is_sampled=True, range=(1e-10, 1e-5), scale="log"
            ),
            "g_K": IndependentScalarParameter(
                1e-7, is_sampled=True, range=(1e-12, 1e-6), scale="log"
            ),
            "E_L": IndependentScalarParameter(
                -0.060, is_sampled=True, range=(-0.080, -0.040)
            ),
            "C_m": IndependentScalarParameter(1e-10),
            "ratio": DerivedScalarParameter("g_Na / g_K"),
        },
        constraints=constraints,
    )


def int_bank() -> ParameterBank:
    return ParameterBank(
        {
            "g": IndependentScalarParameter(
                1e-8, is_sampled=True, range=(1e-10, 1e-5), scale="log"
            ),
            "n_seg": IndependentScalarParameter(3, is_sampled=True, range=(1, 9)),
            "active": IndependentScalarParameter(
                False, is_sampled=True, range=(False, True)
            ),
        }
    )


def log_error(ps) -> float:
    return float(
        np.log10(ps["g_Na"] / G_NA) ** 2
        + np.log10(ps["g_K"] / G_K) ** 2
        + ((ps["E_L"] + 0.065) / 0.01) ** 2
    )


# ------------------------------------------------------------- cma_options


def test_options_put_log_and_linear_parameters_in_the_unit_box():
    setup = cma_options(neuron_bank())
    # 1e-8 is 2 of 5 decades up; 1e-7 is 5 of 6; -60 mV is the middle.
    np.testing.assert_allclose(setup.x0, [0.4, 5 / 6, 0.5])
    np.testing.assert_allclose(setup.options["bounds"], [[0, 0, 0], [1, 1, 1]])
    assert setup.options["integer_variables"] == []
    assert setup.sigma0 == 0.25


def test_integer_parameters_are_searched_in_whole_steps():
    setup = cma_options(int_bank())
    assert setup.options["integer_variables"] == [1, 2]
    # Half a step of margin gives the end values the same share as the others.
    np.testing.assert_allclose(setup.options["bounds"], [[0, 0.5, -0.5], [1, 9.5, 1.5]])
    np.testing.assert_allclose(setup.options["CMA_stds"], [1, 8, 1])
    np.testing.assert_allclose(setup.x0, [0.4, 3, 0])
    np.testing.assert_allclose(setup.decode([0.4, 7.0, 1.0]), [1e-8, 7, 1])


def test_decode_inverts_encode_and_stays_in_range():
    bank = int_bank()
    setup = cma_options(bank)
    x = np.array([[3e-9, 4, 1], [1e-5, 9, 0]])
    np.testing.assert_allclose(setup.decode(setup.encode(x)), x)
    out = setup.decode([[-5.0, 9.5, 1.5], [7.0, 0.5, -0.5]])
    np.testing.assert_allclose(out, [[1e-10, 9, 1], [1e-5, 1, 0]])


def test_log_uniform_prior_is_log_scaled_once():
    def bank(**kwargs):
        g = {"is_sampled": True, "range": (1e-10, 1e-5), **kwargs}
        return ParameterBank(
            {
                "g_Na": IndependentScalarParameter(1e-8, **g),
                "g_K": IndependentScalarParameter(1e-6, **g),
            }
        )

    prior = {"kind": "loguniform", "low": 1e-10, "high": 1e-5}
    for b in (
        bank(scale="log"),
        bank(distribution=prior),
        bank(distribution=prior, scale="log"),
    ):
        setup = cma_options(b)
        np.testing.assert_allclose(setup.x0, [0.4, 0.8])  # decades 2 and 4 of 5
        np.testing.assert_allclose(setup.decode([0.2, 0.6]), [1e-9, 1e-7])


def test_start_points():
    bank = neuron_bank()
    np.testing.assert_allclose(cma_options(bank, x0="center").x0, [0.5] * 3)
    row = bank.array_to_instance(np.array([1e-10, 1e-6, -0.05]))
    np.testing.assert_allclose(cma_options(bank, x0=row).x0, [0, 1, 0.75])
    array = np.array([1e-10, 1e-6, -0.05])
    np.testing.assert_allclose(cma_options(bank, x0=array).x0, [0, 1, 0.75])
    with pytest.raises(ValueError, match="x0"):
        cma_options(bank, x0="middle")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="one parameter set"):
        cma_options(bank, x0=np.ones((2, 3)))
    with pytest.raises(ValueError, match="outside"):
        cma_options(bank, x0=np.array([1.0, 1e-7, -0.05]))


def test_bad_setup_is_rejected():
    with pytest.raises(ValueError, match="space"):
        cma_options(neuron_bank(), space="log")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sigma0"):
        cma_options(neuron_bank(), sigma0=0.0)
    with pytest.raises(ValueError, match="no sampled"):
        cma_options(ParameterBank({"a": IndependentScalarParameter(1.0)}))
    unbounded = ParameterBank(
        {
            "a": IndependentScalarParameter(
                0.0,
                is_sampled=True,
                distribution={"kind": "normal", "loc": 0.0, "scale": 1.0},
            )
        }
    )
    with pytest.raises(ValueError, match="finite bounds"):
        cma_options(unbounded)


def test_options_work_with_pycma_directly():
    import cma

    bank = neuron_bank()
    setup = cma_options(bank)
    x, _ = cma.fmin2(
        lambda z: log_error(bank.array_to_instance(setup.decode(z))),
        setup.x0,
        setup.sigma0,
        {**setup.options, "seed": 1, "verbose": -9, "verb_log": 0, "ftarget": 1e-6},
    )
    np.testing.assert_allclose(setup.decode(x)[:2], [G_NA, G_K], rtol=0.01)


# ---------------------------------------------------------------- minimize


def test_minimize_recovers_conductances():
    res = minimize(neuron_bank(), log_error, seed=0, ftarget=1e-8)
    assert res.value < 1e-8
    assert res.best["g_Na"] == pytest.approx(G_NA, rel=1e-3)
    assert res.best["g_K"] == pytest.approx(G_K, rel=1e-3)
    assert res.best["C_m"] == 1e-10
    assert res.best["ratio"] == pytest.approx(G_NA / G_K, rel=1e-3)
    assert "ftarget" in res.stop
    assert res.evaluations == len(res.history)


def test_history_lists_every_candidate():
    res = minimize(neuron_bank(), log_error, seed=0, popsize=6, maxiter=4)
    h = res.history
    assert list(h.columns) == [
        *("g_Na", "g_K", "E_L", "C_m", "ratio"),
        *("iteration", "objective", "feasible"),
    ]
    assert h["iteration"].value_counts().to_dict() == {0: 6, 1: 6, 2: 6, 3: 6}
    assert h["objective"].min() == res.value
    row = h.loc[h["objective"].idxmin()]
    assert row["g_Na"] == res.best["g_Na"]
    assert h["g_Na"].between(1e-10, 1e-5).all()


def test_integer_and_bool_parameters_reach_interior_values():
    def fn(ps):
        assert isinstance(ps["n_seg"], int) and isinstance(ps["active"], bool)
        return (
            np.log10(ps["g"] / 1e-7) ** 2 + (ps["n_seg"] - 6) ** 2 + (not ps["active"])
        )

    res = minimize(int_bank(), fn, seed=3, ftarget=1e-6, maxfevals=3000)
    assert res.best["n_seg"] == 6
    assert res.best["active"] is True
    assert res.value < 1e-6
    assert set(res.history["n_seg"]) <= set(range(1, 10))


def test_vector_parameter():
    bank = ParameterBank(
        {
            "g": IndependentVectorParameter(
                np.array([1e-8, 1e-8, 1e-8]),
                is_sampled=True,
                range=(1e-10, 1e-5),
                scale="log",
            )
        }
    )
    target = np.array([1e-9, 1e-7, 1e-6])
    res = minimize(
        bank, lambda ps: np.sum(np.log10(ps["g"] / target) ** 2), seed=0, ftarget=1e-8
    )
    np.testing.assert_allclose(res.best["g"], target, rtol=1e-3)


def test_seed_is_reproducible_and_global_random_state_is_untouched():
    def fn(ps):
        np.random.rand()  # a simulator drawing from the global state
        return np.log10(ps["g"] / 1e-7) ** 2 + (ps["n_seg"] - 6) ** 2

    np.random.seed(1)
    a = minimize(int_bank(), fn, seed=5, maxiter=15).history
    after = np.random.rand()
    np.random.seed(2)
    b = minimize(int_bank(), fn, seed=5, maxiter=15).history
    pd.testing.assert_frame_equal(a, b)
    np.random.seed(1)
    np.random.rand(len(a))
    assert np.random.rand() == after
    c = minimize(int_bank(), fn, seed=6, maxiter=15).history
    assert not a["g"].equals(c["g"])


def test_failed_simulations_are_ranked_last():
    def fn(ps):
        return np.nan if ps["E_L"] < -0.066 else log_error(ps)

    for mode in ("penalty", "cma_constrained"):
        res = minimize(neuron_bank(), fn, seed=0, constraints=mode, maxfevals=1500)
        assert res.history["objective"].isna().any()
        assert res.value < 1e-6


def test_options_the_adapter_owns_are_rejected():
    with pytest.raises(TypeError, match="bounds"):
        minimize(neuron_bank(), log_error, bounds=[0, 1])
    with pytest.raises(ValueError, match="not a valid option"):
        minimize(neuron_bank(), log_error, bogus=1)
    with pytest.raises(ValueError, match="constraints"):
        minimize(neuron_bank(), log_error, constraints="ignore")  # type: ignore[arg-type]


def test_parameter_named_like_a_history_column_is_rejected():
    bank = ParameterBank(
        {"objective": IndependentScalarParameter(0.5, is_sampled=True, range=(0, 1.0))}
    )
    with pytest.raises(ValueError, match="objective"):
        BankCMA(bank)


# ------------------------------------------------------------- constraints


@pytest.mark.parametrize("mode", ["penalty", "cma_constrained"])
def test_constrained_optimum_on_the_boundary(mode):
    # Unconstrained optimum has ratio 40, so ratio <= 10 is active. With equal
    # weights the two log errors split log10(40 / 10) evenly: 2 * 0.30103**2.
    expected = 2 * (np.log10(4) / 2) ** 2
    bank = neuron_bank(["ratio <= 10"])
    res = minimize(bank, log_error, seed=0, constraints=mode, maxfevals=4000)
    assert res.best["ratio"] <= 10
    assert res.value == pytest.approx(expected, rel=0.02)


@pytest.mark.parametrize("seed", range(6))
def test_constraint_fn_handles_two_active_constraints(seed):
    # g_K = 3e-9 and ratio = 10, so g_Na = 3e-8.
    expected = np.log10(2e-7 / 3e-8) ** 2 + np.log10(5e-9 / 3e-9) ** 2
    res = minimize(
        neuron_bank(["ratio <= 10", "g_K <= 3e-9"]),
        log_error,
        seed=seed,
        constraints="cma_constrained",
        constraint_fn=lambda ps: np.log10([ps["ratio"] / 10, ps["g_K"] / 3e-9]),
        maxfevals=1200,
    )
    assert res.best["ratio"] <= 10 and res.best["g_K"] <= 3e-9
    assert res.value == pytest.approx(expected, rel=0.02)
    assert res.history["feasible"].any() and not res.history["feasible"].all()


def test_constraint_fn_without_bank_constraints_defines_feasibility():
    res = minimize(
        neuron_bank(),
        log_error,
        seed=0,
        constraints="cma_constrained",
        constraint_fn=lambda ps: [np.log10(ps["ratio"] / 10)],
        maxfevals=600,
    )
    assert res.best["ratio"] <= 10
    with pytest.raises(ValueError, match="cma_constrained"):
        BankCMA(neuron_bank(), constraint_fn=lambda ps: [0.0])


def test_penalty_never_simulates_infeasible_sets():
    seen = []

    def fn(ps):
        seen.append(ps["ratio"])
        return log_error(ps)

    # The defaults (ratio 0.1) break this constraint, so the start is infeasible.
    res = minimize(neuron_bank(["ratio > 5"]), fn, seed=0, maxfevals=2000)
    assert min(seen) > 5
    assert res.evaluations == len(seen) < len(res.history)
    assert res.history.loc[~res.history["feasible"], "objective"].isna().all()
    assert res.value < 1e-6


def test_no_feasible_start_is_an_error():
    with pytest.raises(ValueError, match="feasible x0.*max_attempts"):
        minimize(neuron_bank(["ratio > 1e30"]), log_error, seed=0, maxiter=5)


def test_every_simulation_fails():
    res = minimize(neuron_bank(), lambda ps: np.nan, seed=0, maxiter=5)
    assert res.best is None
    assert np.isnan(res.value)
    assert len(res.history) == res.evaluations


@pytest.mark.parametrize("seed", range(8))
def test_narrow_feasible_region_with_an_infeasible_start(seed):
    # 0.4% of the box is feasible and the default start is not in it.
    bank = neuron_bank(["ratio > 39", "ratio < 41"])
    res = minimize(bank, log_error, seed=seed, maxfevals=1200)
    assert res.value < 1e-3


def test_narrow_prior_does_not_hide_the_feasible_region():
    narrow = {"kind": "normal", "loc": 0.5, "scale": 0.02}
    bank = ParameterBank(
        {
            "a": IndependentScalarParameter(
                0.5, is_sampled=True, range=(0.0, 1.0), distribution=narrow
            ),
            "b": IndependentScalarParameter(0.5, is_sampled=True, range=(0.0, 1.0)),
        },
        constraints=["a > 0.65"],
    )
    res = minimize(bank, lambda ps: (ps["a"] - 0.8) ** 2 + ps["b"] ** 2, seed=0)
    assert res.best["a"] == pytest.approx(0.8, abs=1e-3)


@pytest.mark.parametrize("seed", range(3))
def test_constrained_ftarget_is_met_by_a_feasible_set(seed):
    res = minimize(
        neuron_bank(["ratio <= 10"]),  # feasible optimum 0.1812
        log_error,
        seed=seed,
        constraints="cma_constrained",
        constraint_fn=lambda ps: [np.log10(ps["ratio"] / 10)],
        ftarget=0.19,
        maxfevals=2000,
    )
    assert res.stop == {"ftarget": 0.19}
    assert res.value <= 0.19
    assert res.best["ratio"] <= 10


def test_yes_no_constraints_recommend_constraint_fn():
    with pytest.warns(UserWarning) as caught:
        minimize(
            neuron_bank(["ratio <= 10"]),
            log_error,
            seed=0,
            constraints="cma_constrained",
            maxiter=20,
        )
    assert len(caught) == 1
    assert "constraint_fn" in str(caught[0].message)


# ---------------------------------------------------------------- stopping


def voltage_error_squared(ps) -> float:
    """Mean squared error in V^2 of a passive response: about 1e-3 and below."""
    t = np.linspace(0, 0.05, 50)

    def trace(g, c, e):
        return e + 1e-11 / g * (1 - np.exp(-t * g / c))

    fit = trace(ps["g_Na"], ps["C_m"], ps["E_L"])
    return float(np.mean((fit - trace(2e-8, 1e-10, -0.065)) ** 2))


@pytest.mark.parametrize("scale", [1e-22, 1.0, 1e15])
@pytest.mark.parametrize("seed", range(2))
def test_convergence_does_not_depend_on_the_objective_units(scale, seed):
    res = minimize(
        neuron_bank(), lambda ps: scale * log_error(ps), seed=seed, maxfevals=3000
    )
    assert res.value / scale < 1e-9
    assert res.best["g_Na"] == pytest.approx(G_NA, rel=1e-3)
    assert "maxfevals" not in res.stop  # it still stops by itself


def test_objective_in_volts_squared():
    bank = neuron_bank()
    res = minimize(bank, voltage_error_squared, seed=0, maxfevals=3000)
    assert res.best["g_Na"] == pytest.approx(2e-8, rel=1e-3)
    assert res.best["E_L"] == pytest.approx(-0.065, abs=1e-6)


def test_small_units_with_constraints():
    expected = 2 * (np.log10(4) / 2) ** 2
    for mode, margins in (
        ("penalty", None),
        ("cma_constrained", lambda ps: [np.log10(ps["ratio"] / 10)]),
    ):
        res = minimize(
            neuron_bank(["ratio <= 10"]),
            lambda ps: 1e-22 * log_error(ps),
            seed=0,
            constraints=mode,
            constraint_fn=margins,
            maxfevals=2000,
        )
        assert res.value / 1e-22 == pytest.approx(expected, rel=0.02)


def test_exploding_simulations_do_not_loosen_the_tolerances():
    def fn(ps):  # 1e30 over most of the box
        error = log_error(ps)
        return error if error < 2 else 1e30 * error

    res = minimize(neuron_bank(), fn, seed=0, maxfevals=3000)
    assert res.value < 1e-9


@pytest.mark.parametrize("seed", range(5))
def test_graded_penalties_do_not_loosen_the_tolerances(seed):
    def fn(ps):  # penalties in nearly all early batches
        error = log_error(ps)
        return error if error < 0.5 else 1e12 * (1 + error)

    res = minimize(neuron_bank(), fn, seed=seed, maxfevals=3000)
    assert res.value < 1e-9


@pytest.mark.parametrize("failed", [1e9, np.nan])
@pytest.mark.parametrize("seed", range(6))
def test_failures_over_most_of_the_box_in_volts_squared(seed, failed):
    def fn(ps):
        tau = ps["C_m"] / ps["g_Na"]
        return voltage_error_squared(ps) if 2e-3 < tau < 2e-2 else failed

    res = minimize(neuron_bank(), fn, seed=seed, maxfevals=3000)
    if failed == 1e9 and "tolflatfitness" in res.stop:
        # Batches of nothing but the same penalty give no direction. NaN does.
        assert (res.history["objective"].tail(14) == 1e9).all()
    else:
        assert res.value**0.5 < 1e-8  # 0.01 uV


def test_explicit_tolerances_are_absolute():
    res = minimize(neuron_bank(), log_error, seed=0, tolfun=1e-2, tolfunhist=0)
    assert res.stop == {"tolfun": 1e-2}
    assert res.value < 0.1


def test_single_parameter_bank_is_rejected():
    bank = ParameterBank(
        {
            "g": IndependentScalarParameter(
                1e-8, is_sampled=True, range=(1e-10, 1e-5), scale="log"
            )
        }
    )
    with pytest.raises(ValueError, match="minimize_scalar"):
        minimize(bank, lambda ps: ps["g"])


# ----------------------------------------------------------------- BankCMA


def test_ask_tell_batches():
    bank = neuron_bank()
    opt = BankCMA(bank, seed=0, popsize=8, ftarget=1e-6)
    while not opt.stop():
        batch = opt.ask()
        assert isinstance(batch, pd.DataFrame)
        assert list(batch.columns) == bank.names
        assert len(batch) == 8
        opt.tell([log_error(row) for _, row in batch.iterrows()])
    assert opt.result().value < 1e-6


def test_ask_tell_matches_minimize():
    opt = BankCMA(neuron_bank(), seed=4, maxiter=6)
    while not opt.stop():
        opt.tell([log_error(row) for _, row in opt.ask().iterrows()])
    expected = minimize(neuron_bank(), log_error, seed=4, maxiter=6)
    pd.testing.assert_frame_equal(opt.result().history, expected.history)


def test_ask_returns_only_feasible_rows_in_penalty_mode():
    opt = BankCMA(neuron_bank(["ratio > 1"]), seed=0, popsize=10)
    batch = opt.ask()
    assert 0 < len(batch) < 10
    assert (batch["ratio"] > 1).all()
    assert list(batch.index) == list(range(len(batch)))
    opt.tell(np.zeros(len(batch)))
    assert len(opt.result().history) == 10


def test_tell_aligns_a_series_by_index():
    a, b = (BankCMA(neuron_bank(), seed=0) for _ in range(2))
    values = pd.Series([log_error(r) for _, r in a.ask().iterrows()])
    b.ask()
    a.tell(values)
    b.tell(values.iloc[::-1])  # parallel results that came back out of order
    pd.testing.assert_frame_equal(a.result().history, b.result().history)
    a.ask()
    with pytest.raises(ValueError, match="index"):
        a.tell(values.rename(lambda i: i + 1))


def test_ask_tell_misuse():
    opt = BankCMA(neuron_bank(), seed=0)
    with pytest.raises(RuntimeError, match="ask"):
        opt.tell([1.0])
    n = len(opt.ask())
    with pytest.raises(RuntimeError, match="tell"):
        opt.ask()
    with pytest.raises(ValueError, match=f"{n} values"):
        opt.tell([1.0])
    opt.tell(np.arange(n))  # the batch is still pending after the error


@pytest.mark.parametrize("mode", ["penalty", "cma_constrained"])
def test_pickle_resumes_the_same_run(mode):
    opt = BankCMA(neuron_bank(["ratio <= 10"]), seed=0, constraints=mode)
    for _ in range(3):
        opt.tell([log_error(r) for _, r in opt.ask().iterrows()])
    again = pickle.loads(pickle.dumps(opt))
    batch = opt.ask()
    pd.testing.assert_frame_equal(batch, again.ask())
    waiting = pickle.loads(pickle.dumps(opt))  # saved while simulations run
    values = [log_error(r) for _, r in batch.iterrows()]
    opt.tell(values)
    waiting.tell(values)
    pd.testing.assert_frame_equal(opt.ask(), waiting.ask())


def test_missing_library_names_the_extra(monkeypatch):
    real = builtins.__import__

    def fake(name, *args, **kwargs):
        if name == "cma":
            raise ImportError("No module named 'cma'")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)
    cma_options(neuron_bank())  # needs no library
    with pytest.raises(
        ImportError,
        match=r"pip install \"jscip\[cma\] @ git\+https://github.com/jmrfox/jscip.git\"",
    ):
        BankCMA(neuron_bank())


def test_minimize_rosenbrock_in_log_conductance_space():
    """End to end: a curved valley in log10 conductance, minimum at 1e-7, 1e-8."""

    def rosenbrock(ps):
        a = np.log10(ps["g_Na"]) + 8.0  # 1 at 1e-7
        b = np.log10(ps["g_K"]) + 9.0  # 1 at 1e-8
        return (1 - a) ** 2 + 100 * (b - a**2) ** 2 + (ps["E_L"] + 0.065) ** 2 * 1e4

    res = minimize(neuron_bank(), rosenbrock, seed=1, ftarget=1e-8, maxfevals=5000)
    assert res.best["g_Na"] == pytest.approx(1e-7, rel=1e-2)
    assert res.best["g_K"] == pytest.approx(1e-8, rel=1e-2)
    assert res.best["E_L"] == pytest.approx(-0.065, abs=1e-4)
