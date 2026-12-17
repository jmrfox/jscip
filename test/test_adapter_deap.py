"""DEAP adapter: individuals, populations, bounded operators, hall of fame."""

import copy
import pickle
import random

import numpy as np
import pytest

from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
)

pytest.importorskip("deap")

from deap import algorithms, base, creator, tools  # noqa: E402

from jscip.adapters.deap import (  # noqa: E402
    hof_to_dataframe,
    individual_to_instance,
    register_bank,
)


def neuron_bank(**kwargs):
    """SI units: conductances in S, capacitance in F, potentials in V."""
    return ParameterBank(
        {
            "g_leak": IndependentScalarParameter(
                5e-9, is_sampled=True, range=(1e-10, 1e-6), scale="log"
            ),
            "g_h": IndependentScalarParameter(
                1e-9, is_sampled=True, range=(1e-12, 1e-7), scale="log"
            ),
            "E_leak": IndependentScalarParameter(
                -0.07, is_sampled=True, range=(-0.09, -0.05)
            ),
            "n_seg": IndependentScalarParameter(3, is_sampled=True, range=(1, 9)),
            "C_m": IndependentScalarParameter(1e-10),
            "tau": DerivedScalarParameter("C_m / (g_leak + g_h)"),
        },
        constraints=["g_h < g_leak"],
        **kwargs,
    )


def toolbox_for(bank, **kwargs):
    toolbox = base.Toolbox()
    register_bank(toolbox, bank, **kwargs)
    return toolbox


# ------------------------------------------------------ individual_to_instance


def test_unit_individual_is_a_position_between_the_bounds():
    # Halfway between 1e-10 and 1e-6 in log10 is 1e-8.
    ps = individual_to_instance(neuron_bank(), [0.5, 0.0, 0.25, 1.0])
    assert ps["g_leak"] == pytest.approx(1e-8)
    assert ps["g_h"] == pytest.approx(1e-12)
    assert ps["E_leak"] == pytest.approx(-0.08)
    assert ps["n_seg"] == 9 and isinstance(ps["n_seg"], int | np.integer)
    assert ps["C_m"] == 1e-10
    assert ps["tau"] == pytest.approx(1e-10 / (1e-8 + 1e-12))


def test_raw_individual_holds_the_values_themselves():
    ps = individual_to_instance(neuron_bank(), [2e-9, 3e-12, -0.06, 4.4], space="raw")
    assert (ps["g_leak"], ps["g_h"], ps["E_leak"]) == (2e-9, 3e-12, -0.06)
    assert ps["n_seg"] == 4


@pytest.mark.parametrize(
    ("ind", "space"),
    [
        ([0.5, 0.5, -0.07, 0.5], "unit"),  # raw potential read as unit
        ([0.5, 0.5, 0.5, 0.5], "raw"),  # unit values read as raw
        ([0.5, float("nan"), 0.5, 0.5], "unit"),
    ],
)
def test_individual_outside_its_box_is_an_error_not_a_clip(ind, space):
    with pytest.raises(ValueError, match="outside"):
        individual_to_instance(neuron_bank(), ind, space=space)


def test_individual_errors_name_the_problem():
    with pytest.raises(ValueError, match="space"):
        individual_to_instance(neuron_bank(), [0.5] * 4, space="log")
    with pytest.raises(ValueError, match="width 4"):
        individual_to_instance(neuron_bank(), [0.5] * 3)


def test_bank_without_a_finite_box_is_rejected():
    unbounded = ParameterBank(
        {
            "E": IndependentScalarParameter(
                -0.07,
                is_sampled=True,
                distribution={"kind": "normal", "loc": -0.07, "scale": 0.01},
            )
        }
    )
    for space in ("unit", "raw"):
        with pytest.raises(ValueError, match="finite bounds"):
            register_bank(base.Toolbox(), unbounded, space=space)
    with pytest.raises(ValueError, match="no sampled parameters"):
        register_bank(base.Toolbox(), ParameterBank({}))


# --------------------------------------------------------------- register_bank


@pytest.mark.parametrize("space", ["unit", "raw"])
@pytest.mark.parametrize("array_mode", [False, True])
def test_population_follows_the_prior_and_constraints(space, array_mode):
    bank = neuron_bank(array_mode=array_mode)
    toolbox = toolbox_for(bank, space=space)
    random.seed(0)
    pop = toolbox.population(n=200)
    assert len(pop) == 200
    assert all(isinstance(x, float) for x in pop[0])
    sets = [individual_to_instance(bank, ind, space=space) for ind in pop]
    assert all(bank.is_feasible(ps) for ps in sets)
    # Log-uniform on (1e-10, 1e-6): decades are visited evenly, unlike a
    # uniform draw, where 99% of the values are above 1e-8.
    assert np.mean([ps["g_leak"] < 1e-8 for ps in sets]) > 0.2


def test_random_seed_controls_the_population():
    toolbox = toolbox_for(neuron_bank())
    random.seed(3)
    first = [toolbox.individual(), *toolbox.population(n=4)]
    random.seed(3)
    assert [toolbox.individual(), *toolbox.population(n=4)] == first
    assert toolbox.individual() != toolbox.individual()


@pytest.mark.parametrize("method", ["sobol", "lhs", "halton"])
def test_population_from_a_design_is_topped_up_to_n(method):
    bank = neuron_bank()
    toolbox = toolbox_for(bank)
    random.seed(0)
    # About a quarter of the box breaks g_h < g_leak, so the design alone is short.
    assert len(bank.design(64, method=method, seed=0)) < 64
    pop = toolbox.population(n=64, design=method)
    assert len(pop) == 64
    assert all(bank.is_feasible(individual_to_instance(bank, ind)) for ind in pop)


def test_grid_design_is_refused():
    with pytest.raises(ValueError, match="grid"):
        toolbox_for(neuron_bank()).population(n=4, design="grid")


@pytest.mark.parametrize("space", ["unit", "raw"])
def test_mate_and_mutate_stay_inside_the_bounds(space):
    bank = neuron_bank()
    toolbox = toolbox_for(bank, space=space, eta=0.5, indpb=1.0)
    low = bank.lower_bounds if space == "raw" else np.zeros(4)
    high = bank.upper_bounds if space == "raw" else np.ones(4)
    random.seed(0)
    pop = toolbox.population(n=40)
    before = copy.deepcopy(pop)
    for _ in range(20):
        random.shuffle(pop)
        for a, b in zip(pop[::2], pop[1::2], strict=True):
            toolbox.mate(a, b)
            toolbox.mutate(a)
            toolbox.mutate(b)
    values = np.array(pop)
    assert (values >= low).all() and (values <= high).all()
    assert sorted(pop) != sorted(before)


def test_default_individual_copies_and_pickles_with_its_fitness():
    toolbox = toolbox_for(neuron_bank(), weights=(-1.0, 1.0))
    ind = toolbox.individual()
    assert not ind.fitness.valid
    ind.fitness.values = (2.0, 3.0)
    for twin in (copy.deepcopy(ind), pickle.loads(pickle.dumps(ind))):
        assert twin == ind and twin is not ind
        assert twin.fitness.values == (2.0, 3.0)
        assert twin.fitness.weights == (-1.0, 1.0)


def test_own_individual_class_is_used():
    creator.create("JscipTestFitness", base.Fitness, weights=(-1.0,))
    creator.create("JscipTestInd", list, fitness=creator.JscipTestFitness)
    try:
        toolbox = toolbox_for(neuron_bank(), individual=creator.JscipTestInd)
        assert type(toolbox.individual()) is creator.JscipTestInd
        assert type(toolbox.population(n=2)[1]) is creator.JscipTestInd
    finally:
        del creator.JscipTestFitness, creator.JscipTestInd


def test_log_uniform_prior_is_searched_in_log10_exactly_once():
    bank = ParameterBank(
        {
            "g": IndependentScalarParameter(
                1e-8,
                is_sampled=True,
                distribution={"kind": "loguniform", "low": 1e-10, "high": 1e-6},
            )
        }
    )
    assert individual_to_instance(bank, [0.5])["g"] == pytest.approx(1e-8)
    assert individual_to_instance(bank, [0.25])["g"] == pytest.approx(1e-9)
    random.seed(0)
    # A log-uniform prior is uniform in unit space: mean 1/2, sd 1/sqrt(12).
    genes = np.array(toolbox_for(bank).population(n=2000))
    assert genes.mean() == pytest.approx(0.5, abs=0.03)
    assert genes.std() == pytest.approx(0.2887, abs=0.02)
    raw = toolbox_for(bank, space="raw").population(n=2000)
    assert np.mean(np.array(raw) < 1e-8) == pytest.approx(0.5, abs=0.05)


# ------------------------------------------------------------ hof_to_dataframe


def test_hof_to_dataframe_lists_parameters_and_scores_best_first():
    bank = neuron_bank()
    toolbox = toolbox_for(bank, weights=(-1.0, -1.0))
    pop = toolbox.population(n=3)
    for ind, score in zip(pop, [3.0, 1.0, 2.0], strict=True):
        ind.fitness.values = (score, 10 * score)
    hof = tools.HallOfFame(3)
    hof.update(pop)
    df = hof_to_dataframe(bank, hof)
    assert list(df.columns) == [*bank.names, "objective_0", "objective_1"]
    assert df["objective_0"].tolist() == [1.0, 2.0, 3.0]
    assert df["g_leak"][0] == individual_to_instance(bank, pop[1])["g_leak"]
    named = hof_to_dataframe(bank, hof, objective_names=["R_in", "tau_m"])
    assert named["tau_m"].tolist() == [10.0, 20.0, 30.0]
    with pytest.raises(ValueError, match="already"):
        hof_to_dataframe(bank, hof, objective_names=["R_in", "tau"])
    with pytest.raises(ValueError, match="2 objective"):
        hof_to_dataframe(bank, hof, objective_names=["R_in"])


def test_hof_to_dataframe_without_scores_or_rows():
    bank = neuron_bank()
    assert list(hof_to_dataframe(bank, [[0.5] * 4]).columns) == bank.names
    empty = hof_to_dataframe(bank, tools.HallOfFame(5))
    assert len(empty) == 0 and list(empty.columns) == bank.names


def test_vector_parameters_take_one_gene_per_element():
    bank = ParameterBank(
        {
            "g": IndependentVectorParameter(
                np.array([1e-5, 1e-5]), is_sampled=True, range=(1e-6, 1e-2), scale="log"
            ),
            "flag": IndependentScalarParameter(True, is_sampled=True),
        }
    )
    toolbox = toolbox_for(bank)
    assert len(toolbox.individual()) == 3
    ps = individual_to_instance(bank, [0.5, 1.0, 0.2])
    np.testing.assert_allclose(ps["g"], [1e-4, 1e-2])
    assert not ps["flag"]
    assert len(hof_to_dataframe(bank, toolbox.population(n=2))) == 2


# ------------------------------------------------------------------ end to end


def test_ea_mu_plus_lambda_recovers_a_passive_membrane():
    bank = neuron_bank()
    true = {"g_leak": 8e-9, "g_h": 5e-10}

    def loss(ind):
        ps = individual_to_instance(bank, ind)
        return (sum(np.log10(ps[k] / v) ** 2 for k, v in true.items()),)

    toolbox = toolbox_for(bank)
    toolbox.register("evaluate", loss)
    toolbox.decorate(
        "evaluate",
        tools.DeltaPenalty(
            lambda ind: bank.is_feasible(individual_to_instance(bank, ind)), 1e3
        ),
    )
    toolbox.register("select", tools.selTournament, tournsize=3)
    random.seed(1)
    hof = tools.HallOfFame(1)
    algorithms.eaMuPlusLambda(
        toolbox.population(n=32, design="sobol"),
        toolbox,
        mu=32,
        lambda_=32,
        cxpb=0.6,
        mutpb=0.4,
        ngen=25,
        halloffame=hof,
        verbose=False,
    )
    best = hof_to_dataframe(bank, hof).iloc[0]
    assert best["g_leak"] == pytest.approx(true["g_leak"], rel=0.1)
    assert best["g_h"] == pytest.approx(true["g_h"], rel=0.1)
