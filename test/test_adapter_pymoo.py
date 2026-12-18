"""jscip.adapters.pymoo: banks as pymoo multi-objective problems."""

import importlib
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymoo")

from pymoo.algorithms.moo.nsga2 import NSGA2  # noqa: E402
from pymoo.core.population import Population  # noqa: E402
from pymoo.core.result import Result  # noqa: E402
from pymoo.optimize import minimize  # noqa: E402

from jscip import (  # noqa: E402
    ConstraintSamplingError,
    DerivedScalarParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
    ParameterSet,
)
from jscip.adapters.pymoo import (  # noqa: E402
    BankProblem,
    IntegerRepair,
    initial_population,
    result_to_dataframe,
)


def neuron_bank(constraints=()):
    """Conductances in siemens on a log scale, a voltage and a segment count."""
    return ParameterBank(
        {
            "g_Na": IndependentScalarParameter(
                1e-8, is_sampled=True, range=(1e-10, 1e-6), scale="log"
            ),
            "E_L": IndependentScalarParameter(
                -60e-3, is_sampled=True, range=(-80e-3, -40e-3)
            ),
            "n_seg": IndependentScalarParameter(5, is_sampled=True, range=(1, 9)),
            "C_m": IndependentScalarParameter(1e-10),
            "tau": DerivedScalarParameter("C_m / g_Na"),
        },
        constraints=list(constraints),
    )


def tau_and_voltage(ps):
    return ps["tau"], ps["E_L"]


# ------------------------------------------------------------------ problem


def test_unit_problem_gives_the_objective_full_parameter_sets():
    seen = []

    def objective(ps):
        seen.append(ps)
        return tau_and_voltage(ps)

    problem = BankProblem(neuron_bank(), objective, n_obj=2)
    assert (problem.n_var, problem.n_obj, problem.n_ieq_constr) == (3, 2, 0)
    np.testing.assert_array_equal(problem.xl, [0, 0, 0])
    np.testing.assert_array_equal(problem.xu, [1, 1, 1])

    F = problem.evaluate(np.array([[0.5, 0.5, 0.5], [0.0, 1.0, 0.99]]))
    # Halfway in log space between 1e-10 and 1e-6 is 1e-8.
    np.testing.assert_allclose(F, [[1e-2, -60e-3], [1.0, -40e-3]])
    assert all(isinstance(ps, ParameterSet) for ps in seen)
    assert [ps["n_seg"] for ps in seen] == [5, 9]
    assert isinstance(seen[0]["n_seg"], int)


def test_log_uniform_priors_are_searched_once_in_log_space():
    bank = ParameterBank(
        {
            "g": IndependentScalarParameter(
                1e-9,
                is_sampled=True,
                distribution={"kind": "loguniform", "low": 1e-12, "high": 1e-6},
            )
        }
    )
    problem = BankProblem(bank, lambda ps: ps["g"], n_obj=1)
    F = problem.evaluate(np.array([[0.0], [0.5], [1.0]]))
    np.testing.assert_allclose(F[:, 0], [1e-12, 1e-9, 1e-6])
    # The first generation is even across the six decades too.
    X = initial_population(bank, 64, seed=0).get("X")[:, 0]
    np.testing.assert_allclose(np.histogram(X, 4, (0, 1))[0], 16, atol=1)
    raw_problem = BankProblem(bank, lambda ps: ps["g"], n_obj=1, space="raw")
    raw = initial_population(raw_problem, 64, seed=0).get("X")[:, 0]
    np.testing.assert_allclose(raw, 10 ** (6 * X - 12))


def test_raw_problem_uses_the_banks_bounds():
    problem = BankProblem(neuron_bank(), tau_and_voltage, n_obj=2, space="raw")
    np.testing.assert_allclose(problem.xl, [1e-10, -80e-3, 1])
    np.testing.assert_allclose(problem.xu, [1e-6, -40e-3, 9])
    F = problem.evaluate(np.array([1e-9, -70e-3, 3.2]))
    np.testing.assert_allclose(F, [1e-1, -70e-3])


def test_vectorized_objective_gets_one_dataframe():
    calls = []

    def objective(df):
        calls.append(df)
        return df[["tau", "E_L"]]

    problem = BankProblem(neuron_bank(), objective, n_obj=2, vectorized=True)
    X = np.random.default_rng(0).uniform(size=(20, 3))
    F = problem.evaluate(X)
    assert len(calls) == 1 and isinstance(calls[0], pd.DataFrame)
    looped = BankProblem(neuron_bank(), tau_and_voltage, n_obj=2)
    np.testing.assert_allclose(F, looped.evaluate(X))


def test_constraints_become_violation_amounts():
    bank = neuron_bank(["tau <= 0.05", lambda ps: bool(ps["n_seg"] > 2)])
    X = np.array([[0.5, 0.5, 0.5], [0.25, 0.5, 0.0]])
    for vectorized, objective in [
        (False, tau_and_voltage),
        (True, lambda df: df[["tau", "E_L"]].to_numpy()),
    ]:
        problem = BankProblem(bank, objective, n_obj=2, vectorized=vectorized)
        assert problem.n_ieq_constr == 2
        _, G = problem.evaluate(X)
        np.testing.assert_allclose(G, [[-0.04, 0.0], [0.05, 1.0]])


def test_an_objective_that_edits_its_input_does_not_change_the_constraints():
    def objective(df):
        df["g_Na"] = 1.0
        return df[["tau", "E_L"]]

    problem = BankProblem(neuron_bank(["tau <= 0.05"]), objective, 2, vectorized=True)
    _, G = problem.evaluate(np.array([[0.5, 0.5, 0.5]]))
    np.testing.assert_allclose(G, [[-0.04]])


def test_constraints_can_be_left_out():
    problem = BankProblem(
        neuron_bank(["tau <= 0.05"]), tau_and_voltage, 2, n_constr_from_bank=False
    )
    assert problem.n_ieq_constr == 0
    assert problem.evaluate(np.full((4, 3), 0.1)).shape == (4, 2)


def test_vector_parameters_take_one_variable_per_element():
    bank = ParameterBank(
        {
            "w": IndependentVectorParameter(
                np.array([0.1, 0.1]), is_sampled=True, range=(0.0, 2.0)
            )
        }
    )
    problem = BankProblem(bank, lambda ps: ps["w"], n_obj=2)
    np.testing.assert_allclose(problem.evaluate(np.array([0.25, 0.75])), [0.5, 1.5])


def test_single_objective_may_return_a_scalar_or_a_column():
    one = BankProblem(neuron_bank(), lambda ps: ps["E_L"], n_obj=1)
    many = BankProblem(neuron_bank(), lambda df: df["E_L"], n_obj=1, vectorized=True)
    X = np.full((3, 3), 0.5)
    np.testing.assert_allclose(one.evaluate(X), np.full((3, 1), -60e-3))
    np.testing.assert_allclose(many.evaluate(X), np.full((3, 1), -60e-3))


def test_wrong_objective_shapes_are_rejected():
    X = np.full((4, 3), 0.5)
    with pytest.raises(ValueError, match="n_obj=2"):
        BankProblem(neuron_bank(), lambda ps: ps["tau"], n_obj=2).evaluate(X)
    # (n_obj, n) has the right number of values, so pymoo would scramble it.
    transposed = BankProblem(
        neuron_bank(), lambda df: [df["tau"], df["E_L"]], n_obj=2, vectorized=True
    )
    with pytest.raises(ValueError, match=r"\(4, 2\)"):
        transposed.evaluate(X)


def test_invalid_setups_are_rejected():
    with pytest.raises(ValueError, match="space"):
        BankProblem(neuron_bank(), tau_and_voltage, 2, space="log")
    with pytest.raises(ValueError, match="n_obj"):
        BankProblem(neuron_bank(), tau_and_voltage, 0)
    fixed = ParameterBank({"a": IndependentScalarParameter(1.0)})
    with pytest.raises(ValueError, match="no sampled parameters"):
        BankProblem(fixed, tau_and_voltage, 2)
    unbounded = ParameterBank(
        {
            "E_L": IndependentScalarParameter(
                -60.0, is_sampled=True, distribution={"kind": "normal", "loc": -60.0}
            )
        }
    )
    for space in ("unit", "raw"):
        with pytest.raises(ValueError, match="E_L"):
            BankProblem(unbounded, tau_and_voltage, 2, space=space)


@pytest.mark.parametrize("space", ["unit", "raw"])
def test_variables_outside_the_bounds_are_rejected_but_rounding_is_not(space):
    problem = BankProblem(neuron_bank(), tau_and_voltage, 2, space=space)
    width = problem.xu - problem.xl
    edge = problem.to_values(problem.xu + 1e-12 * width)
    np.testing.assert_array_equal(edge, problem.bank.upper_bounds)
    for bad in (
        problem.xu + 0.01 * width,
        problem.xl - 0.01 * width,
        np.full(3, np.nan),
    ):
        with pytest.raises(ValueError, match="outside the bounds"):
            problem.evaluate(bad)


def test_failed_simulations_can_be_replaced_through_pymoo():
    problem = BankProblem(
        neuron_bank(), lambda ps: (np.nan, 1.0), 2, replace_nan_values_by=1e6
    )
    np.testing.assert_allclose(problem.evaluate(np.full(3, 0.5)), [1e6, 1.0])


def test_problem_can_be_pickled_for_parallel_runners():
    problem = BankProblem(neuron_bank(["tau <= 0.05"]), tau_and_voltage, 2)
    X = np.full((2, 3), 0.4)
    again = pickle.loads(pickle.dumps(problem))
    np.testing.assert_allclose(again.evaluate(X)[0], problem.evaluate(X)[0])


# ---------------------------------------------------------- integer repair


@pytest.mark.parametrize("space", ["unit", "raw"])
def test_integer_repair_rounds_only_integer_variables(space):
    problem = BankProblem(neuron_bank(), tau_and_voltage, 2, space=space)
    X = problem.xl + np.random.default_rng(0).uniform(size=(50, 3)) * (
        problem.xu - problem.xl
    )
    repaired = IntegerRepair()(problem, Population.new(X=X.copy())).get("X")
    np.testing.assert_array_equal(repaired[:, :2], X[:, :2])
    n_seg = repaired[:, 2] * 8 + 1 if space == "unit" else repaired[:, 2]
    np.testing.assert_allclose(n_seg, np.round(n_seg), atol=1e-12)
    # It changes the variables, never what gets evaluated.
    np.testing.assert_array_equal(
        problem.bank.array_to_dataframe(problem.to_values(X))["n_seg"], np.round(n_seg)
    )


def test_raw_values_match_what_the_objective_saw():
    bank = ParameterBank(
        {
            "n": IndependentScalarParameter(3, is_sampled=True, range=(1, 9)),
            "flag": IndependentScalarParameter(
                True, is_sampled=True, range=(False, True)
            ),
        }
    )
    problem = BankProblem(bank, lambda ps: (ps["n"], float(ps["flag"])), 2, space="raw")
    X = np.array([[2.153, 0.949], [3.3, 0.5], [2.5, 0.2]])
    F = problem.evaluate(X)
    np.testing.assert_array_equal(problem.to_values(X), F)
    repaired = IntegerRepair()(problem, Population.new(X=X.copy())).get("X")
    np.testing.assert_array_equal(repaired, F)


# ------------------------------------------------------- initial population


def test_initial_population_is_a_seeded_design_of_exactly_n_points():
    bank = neuron_bank()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no Sobol balance warning at n=100
        pop = initial_population(bank, 100, seed=3)
    assert isinstance(pop, Population)
    X = pop.get("X")
    assert X.shape == (100, 3) and X.min() >= 0 and X.max() <= 1
    np.testing.assert_array_equal(X, initial_population(bank, 100, seed=3).get("X"))
    # Log scale: every decade of g_Na gets its share of the points.
    counts = np.histogram(X[:, 0], bins=4, range=(0, 1))[0]
    assert counts.min() >= 22


@pytest.mark.parametrize("method", ["sobol", "lhs", "halton"])
def test_initial_population_is_feasible_and_full_under_constraints(method):
    bank = neuron_bank(["tau <= 0.01"])  # g_Na >= 1e-8, half the log range
    problem = BankProblem(bank, tau_and_voltage, 2, space="raw")
    X = initial_population(problem, 30, method=method, seed=0).get("X")
    assert X.shape == (30, 3)
    assert X[:, 0].min() >= 1e-8 * (1 - 1e-12)
    assert set(X[:, 2]) <= set(range(1, 10))


def test_initial_population_rejects_grids_and_impossible_constraints():
    with pytest.raises(ValueError, match="method"):
        initial_population(neuron_bank(), 10, method="grid")
    with pytest.raises(ConstraintSamplingError):
        initial_population(neuron_bank(["g_Na > 1"]), 8, seed=0)


def test_initial_population_of_a_problem_uses_its_space():
    bank = neuron_bank()
    unit = BankProblem(bank, tau_and_voltage, 2)
    raw = BankProblem(bank, tau_and_voltage, 2, space="raw")
    X_unit = initial_population(unit, 16, seed=0).get("X")
    X_raw = initial_population(raw, 16, seed=0).get("X")
    np.testing.assert_array_equal(X_unit, initial_population(bank, 16, seed=0).get("X"))
    np.testing.assert_allclose(unit.to_values(X_unit), raw.to_values(X_raw))
    assert X_raw[:, 1].max() < 0  # E_L in volts, not in [0, 1]


@pytest.mark.parametrize(("made_for", "used_in"), [("unit", "raw"), ("raw", "unit")])
def test_a_first_generation_from_the_wrong_space_is_an_error(made_for, used_in):
    bank = neuron_bank()
    source = BankProblem(bank, tau_and_voltage, 2, space=made_for)
    problem = BankProblem(bank, tau_and_voltage, 2, space=used_in)
    algorithm = NSGA2(pop_size=20, sampling=initial_population(source, 20, seed=1))
    with pytest.raises(ValueError, match="outside the bounds.*E_L"):
        minimize(problem, algorithm, ("n_gen", 2), seed=1)


def test_initial_population_works_with_array_mode_banks():
    bank = neuron_bank()
    expected = initial_population(bank, 8, seed=0).get("X")
    bank.array_mode = True
    np.testing.assert_array_equal(
        initial_population(bank, 8, seed=0).get("X"), expected
    )


# ------------------------------------------------------------------ results


def solved(problem, X, F):
    """The parts of a pymoo Result that minimize() fills in."""
    res = Result()
    res.problem, res.X, res.F = problem, X, F
    return res


def test_result_has_full_parameter_sets_and_objectives():
    bank = neuron_bank()
    problem = BankProblem(bank, tau_and_voltage, 2)
    X = np.array([[0.5, 0.5, 0.52], [0.25, 0.0, 1.0]])
    df = result_to_dataframe(bank, solved(problem, X, problem.evaluate(X)))
    assert list(df.columns) == [*bank.names, "F0", "F1"]
    np.testing.assert_allclose(df["g_Na"], [1e-8, 1e-9])
    np.testing.assert_allclose(df["F0"], df["tau"])
    assert df["n_seg"].tolist() == [5, 9] and df["n_seg"].dtype.kind == "i"


def test_result_of_a_single_objective_run_is_one_row():
    bank = neuron_bank()
    problem = BankProblem(bank, lambda ps: ps["tau"], 1, space="raw")
    x = np.array([1e-8, -60e-3, 4.0])
    df = result_to_dataframe(
        bank, solved(problem, x, np.array([0.01])), objective_names=["tau_s"]
    )
    assert df.shape == (1, 6)
    assert df.loc[0, "n_seg"] == 4 and df.loc[0, "tau_s"] == 0.01


def test_result_without_feasible_solutions_is_empty():
    bank = neuron_bank()
    df = result_to_dataframe(
        bank, solved(BankProblem(bank, tau_and_voltage, 2), None, None)
    )
    assert df.empty and list(df.columns) == [*bank.names, "F0", "F1"]


def test_result_rejects_a_bank_with_other_parameters():
    bank = neuron_bank()
    X = np.full((1, 3), 0.5)
    res = solved(BankProblem(bank, tau_and_voltage, 2), X, np.ones((1, 2)))
    reordered = ParameterBank(
        {name: bank[name] for name in ["E_L", "g_Na", "n_seg", "C_m", "tau"]}
    )
    with pytest.raises(ValueError, match="E_L.*g_Na"):
        result_to_dataframe(reordered, res)
    # A copy, as after unpickling a result, is fine.
    assert len(result_to_dataframe(bank.copy(), res)) == 1


def test_result_arguments_are_checked():
    bank = neuron_bank()
    X = np.full((1, 3), 0.5)
    res = solved(BankProblem(bank, tau_and_voltage, 2), X, np.ones((1, 2)))
    with pytest.raises(ValueError, match="objective_names"):
        result_to_dataframe(bank, res, objective_names=["only one"])
    with pytest.raises(ValueError, match="tau"):
        result_to_dataframe(bank, res, objective_names=["tau", "other"])
    res.problem = None
    with pytest.raises(TypeError, match="BankProblem"):
        result_to_dataframe(bank, res)


# --------------------------------------------------------------- end to end

C_M, DV, T_REF = 100e-12, 15e-3, 2e-3  # F, V, s
TARGET_HZ, E_SYN, P_SYN = 40.0, 70e-3, 0.5e-12  # Hz, V, W per synapse


def lif_objectives(df):
    """Rate error (Hz) and power (W) of a leaky integrate-and-fire neuron."""
    drive = df["n_syn"] * df["i_syn"]
    v_inf = (drive / df["g_L"]).to_numpy()
    rate = np.zeros(len(df))
    on = v_inf > DV
    tau = C_M / df["g_L"].to_numpy()[on]
    rate[on] = 1 / (T_REF - tau * np.log1p(-DV / v_inf[on]))
    return np.column_stack(
        [np.abs(rate - TARGET_HZ), drive * E_SYN + df["n_syn"] * P_SYN]
    )


def test_nsga2_finds_the_known_rate_energy_trade_off():
    bank = ParameterBank(
        {
            "g_L": IndependentScalarParameter(
                1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"
            ),
            "i_syn": IndependentScalarParameter(
                1e-11, is_sampled=True, range=(1e-12, 1.8e-11), scale="log"
            ),
            "n_syn": IndependentScalarParameter(10, is_sampled=True, range=(1, 50)),
            "R_in": DerivedScalarParameter("1 / g_L"),
        },
        constraints=["R_in <= 5e8"],  # g_L >= 2 nS
    )
    res = minimize(
        BankProblem(bank, lif_objectives, n_obj=2, vectorized=True),
        NSGA2(
            pop_size=100,
            sampling=initial_population(bank, 100, seed=1),
            repair=IntegerRepair(),
        ),
        ("n_gen", 100),
        seed=1,
    )
    front = result_to_dataframe(bank, res, objective_names=["rate_err", "power"])
    assert len(front) > 10
    assert (front["R_in"] <= 5e8).all()

    # Closed form: the cheapest way to reach the target is the smallest leak
    # allowed (2 nS), the current that gives 40 Hz there (about 81 pA) and the
    # fewest synapses that can carry it (5, at up to 18 pA each).
    g = 2e-9
    current = g * DV / (1 - np.exp(-(1 / TARGET_HZ - T_REF) * g / C_M))
    assert current == pytest.approx(81e-12, rel=0.01)
    best_power = current * E_SYN + 5 * P_SYN

    on_target = front[front["rate_err"] < 1.0]
    best = on_target.loc[on_target["power"].idxmin()]
    assert best["n_syn"] == 5
    assert best["g_L"] == pytest.approx(g, rel=0.05)
    assert best["power"] == pytest.approx(best_power, rel=0.05)
    # The other end: silent is the cheapest, and misses the target by 40 Hz.
    cheapest = front.loc[front["power"].idxmin()]
    assert cheapest["rate_err"] == TARGET_HZ and cheapest["n_syn"] == 1


# ----------------------------------------------------------- optional import


def test_missing_pymoo_names_the_extra(monkeypatch):
    for name in [m for m in sys.modules if m.split(".")[0] == "pymoo"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "pymoo", None)  # makes "import pymoo" fail
    monkeypatch.delitem(sys.modules, "jscip.adapters.pymoo")
    with pytest.raises(
        ImportError,
        match=r"pip install \"jscip\[pymoo\] @ git\+https://github.com/jmrfox/jscip.git\"",
    ):
        importlib.import_module("jscip.adapters.pymoo")
