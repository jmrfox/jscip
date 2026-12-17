"""BluePyOpt adapter: BankEvaluator and its use with the DEAP optimisers."""

import pickle

import numpy as np
import pytest

from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
)

pytest.importorskip("bluepyopt")

from bluepyopt.deapext.optimisations import (  # noqa: E402
    DEAPOptimisation,
    IBEADEAPOptimisation,
)
from bluepyopt.evaluators import Evaluator  # noqa: E402
from bluepyopt.parameters import Parameter  # noqa: E402

from jscip.adapters.bluepyopt import (  # noqa: E402
    BankEvaluator,
    hof_to_dataframe,
    individual_to_instance,
)

NAMES = ["R_in", "tau_m", "V_rest"]


def neuron_bank():
    """A passive cell with a leak and an h-type conductance, in SI units."""
    return ParameterBank(
        {
            "g_leak": IndependentScalarParameter(
                5e-9, is_sampled=True, range=(1e-10, 1e-6), scale="log"
            ),
            "g_h": IndependentScalarParameter(
                1e-9, is_sampled=True, range=(1e-12, 1e-7), scale="log"
            ),
            "C_m": IndependentScalarParameter(
                1e-10, is_sampled=True, range=(1e-12, 1e-9), scale="log"
            ),
            "E_leak": IndependentScalarParameter(-0.08),
            "E_h": IndependentScalarParameter(-0.03),
            "g_tot": DerivedScalarParameter("g_leak + g_h"),
        },
        constraints=["g_h < g_leak"],
    )


def features(ps):
    """Input resistance (ohm), membrane time constant (s), rest (V)."""
    v_rest = (ps["g_leak"] * ps["E_leak"] + ps["g_h"] * ps["E_h"]) / ps["g_tot"]
    return np.array([1 / ps["g_tot"], ps["C_m"] / ps["g_tot"], v_rest])


TRUE = {"g_leak": 8e-9, "g_h": 2e-9, "C_m": 2e-10}
# By hand: g_tot = 1e-8 S, so 100 Mohm and 20 ms; rest = -0.64 - 0.06 over 10.
TARGET = np.array([1e8, 0.02, -0.07])
SPREAD = np.array([1e7, 0.002, 0.001])


def scores(ps):
    """Distance from the target in standard deviations, per feature."""
    return np.abs(features(ps) - TARGET) / SPREAD


def unit(**values):
    bank = neuron_bank()
    return bank.to_unit(np.array([values[n] for n in bank.dim_names])).tolist()


# ------------------------------------------------------------------- interface


def test_params_and_objectives_describe_the_bank():
    evaluator = BankEvaluator(neuron_bank(), scores, NAMES)
    assert isinstance(evaluator, Evaluator)
    assert all(isinstance(p, Parameter) for p in evaluator.params)
    assert [p.name for p in evaluator.params] == ["g_leak", "g_h", "C_m"]
    assert evaluator.param_names == ["g_leak", "g_h", "C_m"]
    assert [p.bounds for p in evaluator.params] == [(0.0, 1.0)] * 3
    assert [o.name for o in evaluator.objectives] == NAMES


def test_raw_params_have_the_bank_bounds():
    evaluator = BankEvaluator(neuron_bank(), scores, NAMES, space="raw")
    assert evaluator.params[0].bounds == pytest.approx((1e-10, 1e-6))
    ind = [TRUE["g_leak"], TRUE["g_h"], TRUE["C_m"]]
    assert evaluator.evaluate_with_lists(ind) == pytest.approx([0, 0, 0], abs=1e-9)


def test_lists_and_dicts_give_the_objective_values():
    evaluator = BankEvaluator(neuron_bank(), scores, NAMES)
    # Twice the capacitance doubles tau: 20 ms too slow, at 2 ms per sd.
    ind = unit(g_leak=8e-9, g_h=2e-9, C_m=4e-10)
    result = evaluator.evaluate_with_lists(ind)
    assert isinstance(result, list) and all(type(v) is float for v in result)
    assert result == pytest.approx([0, 10, 0], abs=1e-6)
    assert evaluator.init_simulator_and_evaluate_with_lists(ind) == result
    by_name = dict(zip(evaluator.param_names, ind, strict=True))
    assert evaluator.evaluate_with_dicts(by_name) == dict(
        zip(NAMES, result, strict=True)
    )


def test_objective_fn_may_return_a_dict_or_a_number():
    ind = unit(**TRUE)
    by_name = BankEvaluator(
        neuron_bank(), lambda ps: {"b": 2, "a": 1, "extra": 9}, ["a", "b"]
    )
    assert by_name.evaluate_with_lists(ind) == [1.0, 2.0]
    single = BankEvaluator(neuron_bank(), lambda ps: np.float64(3), ["loss"])
    assert single.evaluate_with_lists(ind) == [3.0]


def test_wrong_number_of_objectives_is_an_error():
    evaluator = BankEvaluator(neuron_bank(), lambda ps: [1.0, 2.0], NAMES)
    with pytest.raises(ValueError, match="returned 2 .* expected 3"):
        evaluator.evaluate_with_lists(unit(**TRUE))
    missing = BankEvaluator(neuron_bank(), lambda ps: {"R_in": 1.0}, NAMES)
    with pytest.raises(ValueError, match="tau_m"):
        missing.evaluate_with_lists(unit(**TRUE))


@pytest.mark.parametrize("names", [[], ["a", "a"], "loss"])
def test_bad_objective_names_are_rejected(names):
    with pytest.raises(ValueError, match="objective_names"):
        BankEvaluator(neuron_bank(), scores, names)


# ------------------------------------------------------------------- penalties


def test_infeasible_individuals_get_the_penalty_without_a_simulation():
    calls = []

    def counted(ps):
        calls.append(ps)
        return scores(ps)

    infeasible = unit(g_leak=1e-9, g_h=1e-8, C_m=1e-10)
    default = BankEvaluator(neuron_bank(), counted, NAMES)
    assert default.evaluate_with_lists(infeasible) == [default.penalty] * 3
    custom = BankEvaluator(neuron_bank(), counted, NAMES, penalty=250)
    assert custom.evaluate_with_lists(infeasible) == [250.0] * 3
    assert calls == []


def test_non_finite_objectives_get_the_penalty():
    evaluator = BankEvaluator(
        neuron_bank(), lambda ps: [1.0, np.nan, np.inf], NAMES, penalty=250
    )
    assert evaluator.evaluate_with_lists(unit(**TRUE)) == [1.0, 250.0, 250.0]


def test_a_score_worse_than_the_penalty_warns():
    evaluator = BankEvaluator(neuron_bank(), lambda ps: 300.0, ["loss"], penalty=250)
    with pytest.warns(RuntimeWarning, match="penalty"):
        assert evaluator.evaluate_with_lists(unit(**TRUE)) == [300.0]


@pytest.mark.parametrize("penalty", [np.nan, np.inf])
def test_penalty_must_be_finite(penalty):
    with pytest.raises(ValueError, match="penalty"):
        BankEvaluator(neuron_bank(), scores, NAMES, penalty=penalty)


# ------------------------------------------------------------------ optimisers


def test_evaluator_pickles_for_parallel_maps():
    evaluator = pickle.loads(pickle.dumps(BankEvaluator(neuron_bank(), scores, NAMES)))
    assert evaluator.evaluate_with_lists(unit(**TRUE)) == pytest.approx(
        [0, 0, 0], abs=1e-6
    )


@pytest.mark.parametrize(
    ("optimiser", "kwargs"),
    [(IBEADEAPOptimisation, {}), (DEAPOptimisation, {"selector_name": "NSGA2"})],
)
def test_optimisers_recover_the_passive_cell(optimiser, kwargs):
    bank = neuron_bank()
    evaluator = BankEvaluator(bank, scores, NAMES)
    start = bank.to_unit(bank.to_array(bank.sample(40, seed=0))).tolist()
    opt = optimiser(evaluator=evaluator, offspring_size=40, seed=1, **kwargs)
    _, hof, _, _ = opt.run(max_ngen=40, parent_population=start)
    df = hof_to_dataframe(bank, hof, objective_names=NAMES)
    assert bank.is_feasible(df).all()
    best = individual_to_instance(bank, hof[0])
    for name, value in TRUE.items():
        assert best[name] == pytest.approx(value, rel=0.2)
    assert df.loc[0, NAMES].tolist() == pytest.approx(list(scores(best)))


def test_optimiser_handles_vectors_ints_and_its_own_start():
    bank = ParameterBank(
        {
            "g": IndependentVectorParameter(
                np.array([1e-5, 1e-5]), is_sampled=True, range=(1e-6, 1e-2), scale="log"
            ),
            "n_seg": IndependentScalarParameter(3, is_sampled=True, range=(1, 9)),
        }
    )

    def loss(ps):
        return float(np.sum((np.log10(ps["g"]) + 4) ** 2) + (ps["n_seg"] - 5) ** 2)

    evaluator = BankEvaluator(bank, loss, ["loss"])
    assert evaluator.param_names == ["g[0]", "g[1]", "n_seg"]
    opt = IBEADEAPOptimisation(evaluator=evaluator, offspring_size=20, seed=1)
    _, hof, _, _ = opt.run(max_ngen=15)
    df = hof_to_dataframe(bank, hof, objective_names=["loss"])
    assert df["n_seg"][0] == 5
    assert df["loss"][0] < 0.1
