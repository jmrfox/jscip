"""Optuna adapter: search space, seeding, constraints, objectives, results."""

import importlib
import math
import sys

import numpy as np
import pytest

from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
    ParameterSet,
)

optuna = pytest.importorskip("optuna")

from jscip.adapters.optuna import (  # noqa: E402
    constraints_func,
    enqueue_design,
    make_objective,
    params_from_trial,
    study_to_dataframe,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def neuron_bank(constraints=("g_Na > 3 * g_K",)):
    """Conductances in siemens over decades, a capacitance, int, bool, vector."""
    return ParameterBank(
        {
            "g_Na": IndependentScalarParameter(
                1e-6, is_sampled=True, range=(1e-9, 1e-3), scale="log"
            ),
            "C_m": IndependentScalarParameter(
                2e-12, is_sampled=True, range=(1e-12, 9e-12)
            ),
            "T_ms": IndependentScalarParameter(500.0),
            "n_seg": IndependentScalarParameter(3, is_sampled=True, range=(1, 9)),
            "has_Ih": IndependentScalarParameter(True, is_sampled=True),
            "g_K": IndependentScalarParameter(
                1e-7, is_sampled=True, range=(1e-10, 1e-4), scale="log"
            ),
            "g_syn": IndependentVectorParameter(
                [1e-10, 1e-9],
                is_sampled=True,
                range=([1e-12, 1e-11], [1e-9, 1e-8]),
                scale="log",
            ),
            "ratio": DerivedScalarParameter("g_Na / g_K"),
        },
        constraints=list(constraints),
    )


def ask(bank, seed=0):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed))
    trial = study.ask()
    return params_from_trial(bank, trial), trial


# ------------------------------------------------------ params_from_trial


def test_params_from_trial_declares_each_parameters_bounds_scale_and_type():
    _, trial = ask(neuron_bank())
    d = optuna.distributions
    assert trial.distributions == {
        "g_Na": d.FloatDistribution(1e-9, 1e-3, log=True),
        "C_m": d.FloatDistribution(1e-12, 9e-12),
        "n_seg": d.IntDistribution(1, 9),
        "has_Ih": d.CategoricalDistribution([False, True]),
        "g_K": d.FloatDistribution(1e-10, 1e-4, log=True),
        "g_syn[0]": d.FloatDistribution(1e-12, 1e-9, log=True),
        "g_syn[1]": d.FloatDistribution(1e-11, 1e-8, log=True),
    }


def test_params_from_trial_returns_a_complete_parameter_set():
    bank = neuron_bank()
    ps, trial = ask(bank)
    assert isinstance(ps, ParameterSet)
    assert list(ps.index) == bank.names
    assert ps["T_ms"] == 500.0
    assert ps["ratio"] == pytest.approx(
        trial.params["g_Na"] / trial.params["g_K"], rel=1e-12
    )
    # Exactly the numbers Optuna recorded, in jscip's types.
    assert ps["g_Na"] == trial.params["g_Na"]
    assert ps["g_syn"].tolist() == [trial.params["g_syn[0]"], trial.params["g_syn[1]"]]
    assert isinstance(ps["n_seg"], (int, np.integer))
    assert isinstance(ps["has_Ih"], (bool, np.bool_))


def test_both_spellings_of_a_log_uniform_prior_are_searched_on_a_log_scale():
    for kwargs in ({"scale": "log"}, {"distribution": {"kind": "loguniform"}}):
        p = IndependentScalarParameter(
            1e-6, is_sampled=True, range=(1e-9, 1e-3), **kwargs
        )
        _, trial = ask(ParameterBank({"g": p}))
        assert trial.distributions["g"] == optuna.distributions.FloatDistribution(
            1e-9, 1e-3, log=True
        )


def test_int_range_with_fractional_ends_uses_the_integers_inside():
    bank = ParameterBank(
        {"n": IndependentScalarParameter(3, is_sampled=True, range=(1.5, 4.5))}
    )
    _, trial = ask(bank)
    assert trial.distributions["n"] == optuna.distributions.IntDistribution(2, 4)


def test_params_from_trial_rejects_unbounded_parameters_before_touching_the_trial():
    bank = ParameterBank(
        {
            "g": IndependentScalarParameter(1.0, is_sampled=True, range=(0.0, 2.0)),
            "E_L": IndependentScalarParameter(
                -60.0,
                is_sampled=True,
                distribution={"kind": "normal", "loc": -60.0, "scale": 5.0},
            ),
        }
    )
    trial = optuna.create_study().ask()
    with pytest.raises(ValueError, match=r"finite.*E_L"):
        params_from_trial(bank, trial)
    assert trial.params == {}


def test_suggest_still_works_but_is_deprecated():
    from jscip.adapters.optuna import suggest

    bank = neuron_bank(constraints=())
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
    study.optimize(lambda t: params_from_trial(bank, t) is None or 0.0, n_trials=1)
    with pytest.warns(DeprecationWarning, match="params_from_trial"):
        old = suggest(bank, study.best_trial)
    new = params_from_trial(bank, study.best_trial)
    assert np.array_equal(bank.to_array(old), bank.to_array(new))


def test_params_from_trial_rebuilds_the_parameter_set_of_a_finished_trial():
    bank = neuron_bank(constraints=())
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
    seen = []

    def objective(trial):
        seen.append(params_from_trial(bank, trial))
        return 0.0

    study.optimize(objective, n_trials=1)
    again = params_from_trial(bank, study.best_trial)
    assert np.array_equal(bank.to_array(again), bank.to_array(seen[0]))


# --------------------------------------------------------- enqueue_design


def test_enqueued_design_points_are_what_the_objective_receives():
    bank = neuron_bank()
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    queued = enqueue_design(study, bank, 32, seed=3)
    assert 0 < len(queued) < 32  # infeasible points are dropped
    seen = []
    study.optimize(
        lambda t: seen.append(params_from_trial(bank, t)) or 0.0, n_trials=len(queued)
    )
    expected = bank.to_array(bank.design(32, method="sobol", seed=3))
    assert np.array_equal(bank.to_array(seen), expected)
    assert np.array_equal(bank.to_array(queued), expected)


def test_prior_method_draws_from_the_prior_that_optuna_cannot_express():
    bank = ParameterBank(
        {
            "E_L": IndependentScalarParameter(
                -60.0,
                is_sampled=True,
                range=(-90.0, -30.0),
                distribution={"kind": "normal", "loc": -60.0, "scale": 2.0},
            )
        }
    )
    study = optuna.create_study()
    queued = enqueue_design(study, bank, 200, method="prior", seed=0)
    assert len(queued) == len(study.trials) == 200
    # Uniform on the range would have a standard deviation of 17.
    assert queued["E_L"].std() == pytest.approx(2.0, abs=0.4)


def test_enqueue_works_with_array_mode_and_database_storage():
    bank = neuron_bank()
    bank.array_mode = True
    study = optuna.create_study(storage="sqlite:///:memory:")
    queued = enqueue_design(study, bank, 4, method="prior", seed=0)
    study.optimize(lambda t: params_from_trial(bank, t)["C_m"], n_trials=4)
    assert [t.value for t in study.trials] == queued["C_m"].tolist()


def test_enqueue_refuses_a_design_with_no_feasible_point():
    bank = neuron_bank(constraints=["g_Na > 1"])
    with pytest.raises(ValueError, match="every point"):
        enqueue_design(optuna.create_study(), bank, 4, seed=0)


# --------------------------------------------- constraints and objectives


def xy_bank(constraints=("x < y", "x + y < 1.5")):
    p = IndependentScalarParameter(0.5, is_sampled=True, range=(0.0, 1.0))
    return ParameterBank({"x": p, "y": p.copy()}, constraints=list(constraints))


def queue(study, *points):
    for x, y in points:
        study.enqueue_trial({"x": x, "y": y})


def state_names(study):
    return [t.state.name for t in study.trials]


FEASIBLE, ONE_BROKEN, BOTH_BROKEN = (0.2, 0.6), (0.6, 0.2), (0.9, 0.8)


def test_constraints_func_is_positive_exactly_for_broken_constraints():
    study = optuna.create_study()
    queue(study, FEASIBLE, ONE_BROKEN, BOTH_BROKEN)
    bank = xy_bank()
    study.optimize(lambda t: params_from_trial(bank, t)["x"], n_trials=3)
    func = constraints_func(bank)
    assert [list(func(t)) for t in study.trials] == [[0, 0], [1, 0], [1, 1]]
    assert list(constraints_func(xy_bank(()))(study.trials[0])) == []


@pytest.mark.parametrize("sampler", ["TPESampler", "NSGAIISampler"])
@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.filterwarnings("ignore::optuna.exceptions.ExperimentalWarning")
def test_constraints_func_plugs_into_samplers(sampler):
    bank = xy_bank()
    study = optuna.create_study(
        sampler=getattr(optuna.samplers, sampler)(
            seed=0, constraints_func=constraints_func(bank)
        )
    )
    study.optimize(lambda t: params_from_trial(bank, t)["x"], n_trials=15)
    assert set(state_names(study)) == {"COMPLETE"}


def test_constraints_func_counts_a_trial_without_parameters_as_broken():
    study = optuna.create_study()

    def objective(trial):
        raise optuna.TrialPruned

    study.optimize(objective, n_trials=1)
    assert constraints_func(xy_bank())(study.trials[0]) == [1.0, 1.0]


def test_prune_skips_the_simulation_for_infeasible_sets():
    study = optuna.create_study()
    queue(study, FEASIBLE, ONE_BROKEN)
    simulated = []
    objective = make_objective(
        xy_bank(), lambda ps: simulated.append((ps["x"], ps["y"])) or ps["x"]
    )
    study.optimize(objective, n_trials=2)
    assert state_names(study) == ["COMPLETE", "PRUNED"]
    assert simulated == [FEASIBLE]
    assert study.best_value == 0.2


@pytest.mark.parametrize(
    ("direction", "worst"), [("minimize", math.inf), ("maximize", -math.inf)]
)
def test_penalty_defaults_to_the_worst_value_for_the_direction(direction, worst):
    study = optuna.create_study(direction=direction)
    queue(study, FEASIBLE, ONE_BROKEN)
    study.optimize(
        make_objective(xy_bank(), lambda ps: ps["x"], infeasible="penalty"),
        n_trials=2,
    )
    assert [t.value for t in study.trials] == [0.2, worst]
    assert study.best_value == 0.2


def test_penalty_in_a_multi_objective_study():
    study = optuna.create_study(directions=["minimize", "maximize"])
    queue(study, FEASIBLE, ONE_BROKEN)
    bank = xy_bank()
    study.optimize(
        make_objective(bank, lambda ps: (ps["x"], ps["y"]), infeasible="penalty"),
        n_trials=2,
    )
    assert study.trials[0].values == [0.2, 0.6]
    assert study.trials[1].values == [math.inf, -math.inf]
    queue(study, ONE_BROKEN)
    study.optimize(
        make_objective(
            bank, lambda ps: (0, 0), infeasible="penalty", penalty=(9.0, -9.0)
        ),
        n_trials=1,
    )
    assert study.trials[2].values == [9.0, -9.0]


def test_bad_objective_options_are_rejected_early():
    with pytest.raises(ValueError, match="infeasible"):
        make_objective(xy_bank(), lambda ps: 0.0, infeasible="ignore")
    with pytest.raises(ValueError, match="penalty"):
        make_objective(xy_bank(), lambda ps: 0.0, penalty=5.0)


@pytest.mark.skipif(
    not hasattr(optuna.trial.Trial, "set_constraint"), reason="needs Optuna 5"
)
def test_objective_reports_constraints_to_the_study():
    study = optuna.create_study()
    queue(study, ONE_BROKEN, FEASIBLE)
    # The broken point has the better penalty value, but is not feasible.
    study.optimize(
        make_objective(
            xy_bank(), lambda ps: ps["x"], infeasible="penalty", penalty=-5.0
        ),
        n_trials=2,
    )
    assert [list(t.constraints.values()) for t in study.trials] == [[1, 0], [0, 0]]
    assert study.best_trial.number == 1


@pytest.mark.skipif(
    not hasattr(optuna.trial.Trial, "set_constraint"), reason="needs Optuna 5"
)
def test_long_constraints_fit_optunas_database_keys():
    long = " and ".join(["x < y"] * 200)
    study = optuna.create_study()
    queue(study, FEASIBLE)
    study.optimize(
        make_objective(xy_bank((long, long)), lambda ps: ps["x"]), n_trials=1
    )
    # Optuna stores them as "constraints:<key>" in a String(512) column.
    keys = list(study.trials[0].constraints)
    assert len(keys) == 2
    assert max(map(len, keys)) < 400


# ----------------------------------------------------- study_to_dataframe


def test_dataframe_has_full_parameter_sets_and_results():
    bank = neuron_bank()
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(make_objective(bank, lambda ps: ps["C_m"]), n_trials=30)
    df = study_to_dataframe(bank, study)
    assert list(df.columns) == [*bank.names, "state", "feasible", "value"]
    assert df.index.name == "number"
    assert df.index.tolist() == list(range(30))
    assert set(df["state"]) == {"COMPLETE", "PRUNED"}
    assert (df["feasible"] == (df["g_Na"] > 3 * df["g_K"])).all()
    assert (df["feasible"] == (df["state"] == "COMPLETE")).all()
    done = df[df["feasible"]]
    assert (done["value"] == done["C_m"]).all()
    assert df.loc[~df["feasible"], "value"].isna().all()
    assert df["n_seg"].dtype.kind == "i"
    assert (df["T_ms"] == 500.0).all()
    # The frame goes straight back into the bank.
    assert np.isfinite(bank.log_prob(done)).all()


def test_dataframe_of_a_multi_objective_study():
    bank = xy_bank()
    study = optuna.create_study(directions=["minimize", "maximize"])
    queue(study, FEASIBLE, ONE_BROKEN)
    study.optimize(make_objective(bank, lambda ps: (ps["x"], ps["y"])), n_trials=2)
    df = study_to_dataframe(bank, study)
    assert df.loc[0, ["values_0", "values_1"]].tolist() == [0.2, 0.6]
    assert df.loc[1, ["values_0", "values_1"]].isna().all()
    study.set_metric_names(["rmse", "spikes"])
    df = study_to_dataframe(bank, study)
    assert df.loc[0, ["values_rmse", "values_spikes"]].tolist() == [0.2, 0.6]


def test_dataframe_leaves_out_trials_without_parameters():
    bank = xy_bank()
    study = optuna.create_study()
    assert len(study_to_dataframe(bank, study)) == 0
    enqueue_design(study, bank, 4, method="prior", seed=0)
    study.optimize(make_objective(bank, lambda ps: ps["x"]), n_trials=1)
    assert study_to_dataframe(bank, study).index.tolist() == [0]


def test_dataframe_rejects_a_study_of_another_bank():
    study = optuna.create_study()
    study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=1)
    with pytest.raises(ValueError, match="y"):
        study_to_dataframe(xy_bank(), study)


def test_dataframe_prefix_avoids_name_clashes():
    bank = ParameterBank(
        {"value": IndependentScalarParameter(0.5, is_sampled=True, range=(0.0, 1.0))}
    )
    study = optuna.create_study()
    study.optimize(make_objective(bank, lambda ps: 7.0), n_trials=1)
    with pytest.raises(ValueError, match="prefix"):
        study_to_dataframe(bank, study)
    df = study_to_dataframe(bank, study, prefix="trial_")
    assert df["trial_value"].tolist() == [7.0]
    assert df["value"].tolist() == [study.trials[0].params["value"]]


def test_dataframe_survives_a_failed_trial_that_cannot_be_rebuilt():
    def picky(ps):
        if ps["x"] > 0.5:
            raise ValueError("no steady state")
        return ps["x"]

    bank = xy_bank(())
    bank.add_parameter("v_rest", DerivedScalarParameter(picky))
    study = optuna.create_study()
    queue(study, FEASIBLE, ONE_BROKEN, FEASIBLE)
    study.optimize(
        make_objective(bank, lambda ps: ps["x"]), n_trials=3, catch=(ValueError,)
    )
    assert state_names(study) == ["COMPLETE", "FAIL", "COMPLETE"]
    assert study_to_dataframe(bank, study).index.tolist() == [0, 2]


def test_dataframe_keeps_trials_whose_simulation_failed():
    study = optuna.create_study()
    queue(study, FEASIBLE)
    bank = xy_bank()
    study.optimize(
        make_objective(bank, lambda ps: 1 / 0), n_trials=1, catch=(ZeroDivisionError,)
    )
    assert study_to_dataframe(bank, study)["state"].tolist() == ["FAIL"]


# ------------------------------------------------------------- whole path


def test_tpe_recovers_toy_conductances():
    """Fit log-scale conductances of a toy cell; TPE must beat its own start."""
    bank = neuron_bank()
    target = {"g_Na": 2e-5, "g_K": 3e-7, "C_m": 4e-12}

    def loss(ps):
        return (
            math.log10(ps["g_Na"] / target["g_Na"]) ** 2
            + math.log10(ps["g_K"] / target["g_K"]) ** 2
            + ((ps["C_m"] - target["C_m"]) / target["C_m"]) ** 2
        )

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    start = enqueue_design(study, bank, 16, seed=0)
    study.optimize(make_objective(bank, loss), n_trials=120)
    df = study_to_dataframe(bank, study)
    best = params_from_trial(bank, study.best_trial)
    assert bank.is_feasible(best)
    assert loss(best) == study.best_value == df["value"].min()
    assert study.best_value < 0.1
    assert study.best_value < df["value"].iloc[: len(start)].min() / 2


def test_the_adapter_imports_without_optuna_and_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "optuna", None)  # makes "import optuna" fail
    monkeypatch.delitem(sys.modules, "jscip.adapters.optuna")
    adapter = importlib.import_module("jscip.adapters.optuna")
    with pytest.raises(
        ImportError,
        match=r'pip install "jscip\[optuna\] @ git\+https://github.com/jmrfox/jscip.git"',
    ):
        adapter.make_objective(xy_bank(), lambda ps: 0.0)
