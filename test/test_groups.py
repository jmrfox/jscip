"""Parameter groups via dotted names: expressions, bank.group, fix/free."""

import numpy as np
import pytest

from jscip import (
    DerivedScalarParameter,
    Expression,
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
)


def neuron_bank() -> ParameterBank:
    """A two-compartment cell: soma and dendrite conductances in S/cm^2."""
    return ParameterBank(
        {
            "soma.gNa": IndependentScalarParameter(
                0.12, is_sampled=True, range=(0.01, 1.0), scale="log"
            ),
            "soma.gK": IndependentScalarParameter(
                0.036, is_sampled=True, range=(0.001, 0.1), scale="log"
            ),
            "soma.cm": IndependentScalarParameter(1.0),
            "dend.Ih.gbar": IndependentScalarParameter(
                1e-4, is_sampled=True, range=(1e-6, 1e-3), scale="log"
            ),
            "dend.gpas": IndependentScalarParameter(
                3e-5, is_sampled=True, range=(1e-6, 1e-4), scale="log"
            ),
            "soma.ratio": DerivedScalarParameter("soma.gNa / soma.gK"),
            "coupling": DerivedScalarParameter("dend.gpas / soma.gK"),
        },
        constraints=["soma.gNa > soma.gK", "dend.gpas < soma.gK"],
    )


# ---------------------------------------------------------------- expressions


def test_expression_reads_dotted_names():
    expr = Expression("soma.gNa / dend.Ih.gbar")
    assert expr.names == ["dend.Ih.gbar", "soma.gNa"]
    assert expr({"soma.gNa": 0.1, "dend.Ih.gbar": 0.05}) == pytest.approx(2.0)


def test_expression_dotted_name_is_a_lookup_not_attribute_access():
    # "x.real" names a parameter called "x.real"; it never reads x's attribute.
    with pytest.raises(KeyError, match="x.real"):
        Expression("x.real")({"x": 3.0})
    with pytest.raises(ValueError, match="not allowed"):
        Expression("(a + b).real")


def test_expression_rejects_method_calls_on_dotted_names():
    with pytest.raises(ValueError, match="functions"):
        Expression("soma.gNa.sum()")


def test_bank_computes_derived_and_constraints_on_dotted_names():
    bank = neuron_bank()
    df = bank.sample(50, seed=1)
    assert np.allclose(df["soma.ratio"], df["soma.gNa"] / df["soma.gK"])
    assert (df["soma.gNa"] > df["soma.gK"]).all()
    assert (df["dend.gpas"] < df["soma.gK"]).all()
    assert bank.dim_names == ["soma.gNa", "soma.gK", "dend.Ih.gbar", "dend.gpas"]


# ---------------------------------------------------------------- groups


def test_groups_lists_top_level_groups_in_order():
    assert neuron_bank().groups == ["soma", "dend"]


def test_group_is_a_bank_of_its_members_with_full_names():
    soma = neuron_bank().group("soma")
    assert isinstance(soma, ParameterBank)
    assert soma.names == ["soma.gNa", "soma.gK", "soma.cm", "soma.ratio"]
    assert soma.dim_names == ["soma.gNa", "soma.gK"]


def test_group_keeps_constraints_that_only_use_its_members():
    soma = neuron_bank().group("soma")
    assert soma.constraints == ["soma.gNa > soma.gK"]
    dend = neuron_bank().group("dend")
    assert dend.constraints == []


def test_group_drops_derived_members_that_need_outside_parameters():
    bank = neuron_bank()
    bank.add_parameter("dend.ratio", DerivedScalarParameter("dend.gpas / soma.gK"))
    assert "dend.ratio" not in bank.group("dend").names


def test_nested_group():
    ih = neuron_bank().group("dend.Ih")
    assert ih.names == ["dend.Ih.gbar"]
    assert neuron_bank().group("dend").groups == ["dend"]


def test_group_is_independent_of_the_bank():
    bank = neuron_bank()
    soma = bank.group("soma")
    soma.parameters["soma.cm"].value = 2.0
    assert bank.parameters["soma.cm"].value == 1.0


def test_group_unknown_name():
    with pytest.raises(KeyError, match="soma, dend"):
        neuron_bank().group("axon")
    with pytest.raises(KeyError):
        neuron_bank().group("som")  # a prefix of a name is not a group


def test_group_samples_and_round_trips():
    soma = neuron_bank().group("soma")
    df = soma.sample(20, seed=0)
    assert list(df.columns) == ["soma.gNa", "soma.gK", "soma.cm", "soma.ratio"]
    assert ParameterBank.from_dict(soma.to_dict()).names == soma.names


@pytest.mark.parametrize("name", ["soma.", ".gNa", "soma..gNa", "a. b"])
def test_malformed_dotted_names_are_rejected(name):
    with pytest.raises(ValueError, match="dotted"):
        ParameterBank({name: IndependentScalarParameter(1.0)})


def test_a_name_cannot_be_both_a_parameter_and_a_group():
    with pytest.raises(ValueError, match="group"):
        ParameterBank(
            {
                "soma": IndependentScalarParameter(1.0),
                "soma.gNa": IndependentScalarParameter(0.1),
            }
        )
    bank = neuron_bank()
    with pytest.raises(ValueError, match="group"):
        bank.add_parameter("soma", IndependentScalarParameter(1.0))
    with pytest.raises(ValueError, match="group"):
        bank.add_parameter("coupling.x", IndependentScalarParameter(1.0))


def test_vector_parameters_in_groups():
    bank = ParameterBank(
        {
            "dend.gbar": IndependentVectorParameter(
                [1e-4, 2e-4], is_sampled=True, range=(1e-6, 1e-3)
            ),
            "soma.g": IndependentScalarParameter(0.1),
        }
    )
    assert bank.group("dend").dim_names == ["dend.gbar[0]", "dend.gbar[1]"]


# ---------------------------------------------------------- parameter sets


def test_parameter_set_access_by_dotted_name_and_group():
    ps = neuron_bank().get_default_values()
    assert ps["soma.gNa"] == 0.12
    soma = ps.group("soma")
    assert list(soma.index) == ["gNa", "gK", "cm", "ratio"]
    assert soma["gNa"] == 0.12
    assert dict(ps.group("dend"))["Ih.gbar"] == 1e-4
    assert list(ps.group("dend.Ih").index) == ["gbar"]
    with pytest.raises(KeyError, match="axon"):
        ps.group("axon")


# ---------------------------------------------------------------- fix / free


def test_fix_a_group_keeps_it_at_its_values():
    bank = neuron_bank()
    fixed = bank.fix("dend")
    assert fixed.dim_names == ["soma.gNa", "soma.gK"]
    df = fixed.sample(10, seed=0)
    assert (df["dend.gpas"] == 3e-5).all()
    assert (df["dend.Ih.gbar"] == 1e-4).all()
    assert bank.dim == 4  # the original bank is unchanged


def test_fix_with_values_from_an_earlier_fit():
    bank = neuron_bank()
    best = bank.sample(seed=3)
    fixed = bank.fix(["soma"], values=best)
    assert fixed.dim_names == ["dend.Ih.gbar", "dend.gpas"]
    assert fixed.parameters["soma.gNa"].value == best["soma.gNa"]
    ps = fixed.array_to_instance(np.array([1e-4, 1e-5]))
    assert ps["soma.gK"] == best["soma.gK"]
    assert ps["soma.ratio"] == pytest.approx(best["soma.gNa"] / best["soma.gK"])


def test_fix_keeps_range_and_prior_for_saving():
    fixed = neuron_bank().fix("soma.gNa", values={"soma.gNa": 0.2})
    cfg = fixed.to_dict()["parameters"]["soma.gNa"]
    assert cfg["is_sampled"] is False
    assert cfg["value"] == 0.2
    assert cfg["range"] == [0.01, 1.0]
    assert cfg["scale"] == "log"


def test_fix_value_outside_range_is_an_error():
    with pytest.raises(ValueError):
        neuron_bank().fix("soma.gNa", values={"soma.gNa": 5.0})


def test_fix_unknown_selection_or_value_name():
    bank = neuron_bank()
    with pytest.raises(KeyError, match="axon"):
        bank.fix("axon")
    with pytest.raises(KeyError, match="soma.gCa"):
        bank.fix("soma", values={"soma.gCa": 1.0})


def test_free_explores_only_the_selection():
    bank = neuron_bank()
    free = bank.free("soma")
    assert free.dim_names == ["soma.gNa", "soma.gK"]
    assert free.parameters["soma.cm"].is_sampled is False  # fixed stays fixed
    assert bank.free(["soma.gNa", "dend.Ih"]).dim_names == [
        "soma.gNa",
        "dend.Ih.gbar",
    ]


def test_free_with_values_for_the_rest():
    bank = neuron_bank()
    best = bank.sample(seed=4)
    free = bank.free("dend", values=best)
    assert free.parameters["soma.gK"].value == best["soma.gK"]


def test_fix_vector_parameter():
    bank = ParameterBank(
        {
            "dend.gbar": IndependentVectorParameter(
                [1e-4, 2e-4], is_sampled=True, range=(1e-6, 1e-3)
            ),
            "soma.g": IndependentScalarParameter(0.1, is_sampled=True, range=(0, 1)),
        }
    )
    fixed = bank.fix("dend", values={"dend.gbar": [5e-4, 6e-4]})
    assert fixed.dim_names == ["soma.g"]
    assert np.allclose(fixed.sample(seed=0)["dend.gbar"], [5e-4, 6e-4])


def test_fixed_bank_feeds_adapters_only_free_dimensions():
    from jscip.adapters.cma import cma_options

    setup = cma_options(neuron_bank().fix("soma.gNa"), sigma0=0.2)
    assert len(setup.x0) == 3
