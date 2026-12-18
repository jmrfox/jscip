"""Settings: fixed simulator options that travel with every parameter set."""

import numpy as np
import pytest

from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    ParameterBank,
    ParameterSet,
    Setting,
)


def cell_bank() -> ParameterBank:
    return ParameterBank(
        {
            "soma.gNa": IndependentScalarParameter(
                0.12, is_sampled=True, range=(0.01, 1.0), scale="log"
            ),
            "soma.gK": IndependentScalarParameter(
                0.036, is_sampled=True, range=(0.001, 0.1), scale="log"
            ),
            "dt": Setting(0.025, unit="ms", description="integration step"),
            "celsius": Setting(34.0, unit="degC"),
            "solver": Setting("cvode"),
            "soma.nseg": Setting(1),
            # Q10 temperature factor uses a setting in an expression.
            "phi": DerivedScalarParameter("3 ** ((celsius - 6.3) / 10)"),
        },
        constraints=["soma.gNa > soma.gK"],
    )


def test_setting_holds_value_unit_and_description():
    s = Setting(0.025, unit="ms", description="integration step")
    assert (s.value, s.unit, s.description) == (0.025, "ms", "integration step")
    assert "0.025" in repr(s) and "ms" in repr(s)
    assert Setting(np.float64(2.0)).value == 2.0
    assert type(Setting(np.int64(3)).value) is int


@pytest.mark.parametrize("value", [[1, 2], {"a": 1}, np.zeros(2), object()])
def test_setting_value_must_be_a_plain_scalar(value):
    with pytest.raises(ValueError, match="Setting"):
        Setting(value)


def test_settings_are_part_of_the_bank_but_not_parameters():
    bank = cell_bank()
    assert list(bank.settings) == ["dt", "celsius", "solver", "soma.nseg"]
    assert bank.names == ["soma.gNa", "soma.gK", "phi"]
    assert bank.dim == 2
    assert bank.dim_names == ["soma.gNa", "soma.gK"]
    assert bank.get_value("dt") == 0.025
    assert bank.groups == ["soma"]


def test_every_parameter_set_carries_the_settings():
    bank = cell_bank()
    ps = bank.sample(seed=0)
    assert isinstance(ps, ParameterSet)
    assert (ps["dt"], ps["celsius"], ps["solver"], ps["soma.nseg"]) == (
        0.025,
        34.0,
        "cvode",
        1,
    )
    assert type(ps["solver"]) is str and type(ps["soma.nseg"]) is int
    assert ps["phi"] == pytest.approx(3 ** ((34.0 - 6.3) / 10))
    assert ps.group("soma")["nseg"] == 1
    assert bank.get_default_values()["solver"] == "cvode"
    assert bank.array_to_instance(np.array([0.1, 0.01]))["dt"] == 0.025


def test_dataframes_carry_the_settings():
    bank = cell_bank()
    df = bank.sample(5, seed=0)
    assert list(df.columns) == [
        "soma.gNa",
        "soma.gK",
        "phi",
        "dt",
        "celsius",
        "solver",
        "soma.nseg",
    ]
    assert (df["solver"] == "cvode").all()
    assert bank.to_array(df).shape == (5, 2)
    design = bank.design(4, seed=0)
    assert (design["dt"] == 0.025).all()
    rows = bank.instances_to_dataframe([bank.sample(seed=i) for i in range(3)])
    assert (rows["celsius"] == 34.0).all()


def test_settings_are_never_sampled_or_scored():
    bank = cell_bank()
    ps = bank.sample(seed=1)
    assert np.isfinite(bank.log_prob(ps))
    assert bank.log_prob(ps) == bank.log_prob(bank.to_array(ps))
    assert bank.lower_bounds.shape == (2,)


def test_setting_can_be_added_and_copied():
    bank = cell_bank()
    bank.add_parameter("v_init", Setting(-65.0, unit="mV"))
    assert "v_init" in bank.settings
    copy = bank.copy()
    copy.settings["dt"].value = 0.01
    assert bank.settings["dt"].value == 0.025
    assert copy.sample(seed=0)["dt"] == 0.01


def test_setting_names_are_checked_against_parameters():
    bank = cell_bank()
    with pytest.raises(KeyError, match="dt"):
        bank.add_parameter("dt", IndependentScalarParameter(0.1))
    with pytest.raises(KeyError, match="soma.gNa"):
        bank.add_parameter("soma.gNa", Setting(1.0))
    with pytest.raises(ValueError, match="group"):
        bank.add_parameter("dt.x", Setting(1.0))


def test_group_takes_its_settings_along():
    soma = cell_bank().group("soma")
    assert list(soma.settings) == ["soma.nseg"]
    assert soma.sample(seed=0)["soma.nseg"] == 1


def test_fix_and_free_keep_settings():
    bank = cell_bank()
    assert bank.fix("soma.gK").sample(seed=0)["solver"] == "cvode"
    assert list(bank.free("soma.gNa").settings) == list(bank.settings)
    # A ParameterSet with settings and derived values can give fixed values.
    best = bank.sample(seed=2)
    assert bank.fix("soma", values=best).dim == 0


def test_merge_brings_settings():
    a = ParameterBank({"x": IndependentScalarParameter(1.0)})
    a.merge(ParameterBank({"dt": Setting(0.1)}))
    assert a.settings["dt"].value == 0.1
    with pytest.raises(KeyError, match="dt"):
        a.merge(ParameterBank({"dt": Setting(0.2)}))
    a.merge(ParameterBank({"dt": Setting(0.2)}), on_collision="overwrite")
    assert a.settings["dt"].value == 0.2


def test_callable_derived_parameter_reads_a_setting():
    bank = cell_bank()
    bank.add_parameter(
        "steps", DerivedScalarParameter(lambda ps: round(100.0 / ps["dt"]))
    )
    assert bank.sample(seed=0)["steps"] == 4000


def test_hypergrid_rows_carry_settings():
    bank = ParameterBank(
        {
            "g": IndependentScalarParameter(
                0.1, is_sampled=True, range=(0.0, 1.0), grid_points=3
            ),
            "dt": Setting(0.025),
        }
    )
    rows = bank.compute_hypergrid()
    assert [r["dt"] for r in rows] == [0.025] * 3
