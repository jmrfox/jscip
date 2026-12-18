"""Study: a folder that keeps evaluated parameter sets with their outputs."""

import json
import pickle
import threading
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from jscip import (  # noqa: E402
    DerivedScalarParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
    ParameterSet,
)
from jscip.runs import RunRecord, Study  # noqa: E402


def neuron_bank():
    """A small neuron-like bank in SI units, with every kind of column."""
    return ParameterBank(
        {
            "g_leak": IndependentScalarParameter(
                1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"
            ),
            "g_dend": IndependentVectorParameter(
                [1e-9, 2e-9],
                is_sampled=True,
                range=([1e-10, 1e-10], [1e-8, 1e-8]),
                scale="log",
            ),
            "n_spines": IndependentScalarParameter(
                3, is_sampled=True, range=(1, 5), param_type="int"
            ),
            "C_m": IndependentScalarParameter(1e-10),
            "tau_m": DerivedScalarParameter("C_m / g_leak"),
        }
    )


def simulate(ps):
    """A stand-in for a simulation: a scalar and a short voltage trace."""
    t = np.linspace(0, 0.05, 6)
    v = -0.07 + 1e-11 / ps["g_leak"] * (1 - np.exp(-t / ps["tau_m"]))
    return {"v_ss": float(v[-1]), "v": v}


@pytest.fixture
def bank():
    return neuron_bank()


@pytest.fixture
def path(tmp_path):
    return tmp_path / "fit-ca1"


# ------------------------------------------------------------- saving rows


def test_rows_come_back_with_parameters_and_outputs(bank, path):
    sets = bank.sample(4, seed=0)
    outputs = [simulate(ps) for _, ps in sets.iterrows()]
    with Study(path, bank) as study:
        study.add(sets, outputs)
    df = Study(path, bank).to_dataframe()

    assert len(df) == 4
    for name in ["g_leak", "n_spines", "C_m", "tau_m", "v_ss"]:
        np.testing.assert_allclose(
            df[name].astype(float), pd.DataFrame(outputs).join(sets)[name], rtol=0
        )
    np.testing.assert_array_equal(df["g_dend[0]"], [g[0] for g in sets["g_dend"]])
    np.testing.assert_array_equal(df["g_dend[1]"], [g[1] for g in sets["g_dend"]])
    np.testing.assert_array_equal(df["v"].iloc[2], outputs[2]["v"])
    assert df["n_spines"].dtype.kind == "i"
    assert list(df["status"]) == ["ok"] * 4
    assert df["error"].isna().all()
    assert df["run_id"].nunique() == 1
    assert list(df["row"]) == [0, 1, 2, 3]


def test_columns_come_in_a_fixed_order(bank, path):
    with Study(path, bank) as study:
        study.add(bank.sample(seed=0), {"v_ss": -0.07}, wall_time=1.5)
    df = study.to_dataframe()
    assert list(df.columns) == [
        "run_id",
        "row",
        "g_leak",
        "g_dend[0]",
        "g_dend[1]",
        "n_spines",
        "C_m",
        "tau_m",
        "v_ss",
        "status",
        "error",
        "wall_time",
    ]
    assert df["wall_time"].iloc[0] == 1.5


def test_one_parameter_set_and_one_output_dict(bank, path):
    ps = bank.sample(seed=1)
    with Study(path, bank) as study:
        study.add(ps, simulate(ps))
    df = study.to_dataframe()
    assert len(df) == 1
    assert df["g_leak"].iloc[0] == ps["g_leak"]


def test_a_list_of_parameter_sets(bank, path):
    sets = [bank.sample(seed=s) for s in range(3)]
    with Study(path, bank) as study:
        study.add(sets, [simulate(ps) for ps in sets])
    df = study.to_dataframe()
    assert list(df["g_leak"]) == [ps["g_leak"] for ps in sets]


def test_a_frame_of_sampled_columns_only_is_completed(bank, path):
    sampled = bank.sample(2, seed=2)[["g_leak", "g_dend", "n_spines"]]
    with Study(path, bank) as study:
        study.add(sampled, [{"v_ss": 0.0}] * 2)
    df = study.to_dataframe()
    assert (df["C_m"] == 1e-10).all()
    np.testing.assert_allclose(df["tau_m"], 1e-10 / sampled["g_leak"], rtol=1e-12)


def test_outputs_as_a_dataframe(bank, path):
    sets = bank.sample(3, seed=0)
    with Study(path, bank) as study:
        study.add(sets, pd.DataFrame({"rate_Hz": [1.0, 2.0, 3.0]}))
    assert list(study.to_dataframe()["rate_Hz"]) == [1.0, 2.0, 3.0]


def test_a_failed_run_keeps_its_error_and_no_outputs(bank, path):
    sets = bank.sample(2, seed=0)
    with Study(path, bank) as study:
        study.add(sets.iloc[[0]], {"v_ss": -0.06})
        study.add(
            sets.iloc[[1]],
            None,
            status="failed",
            error="CVode error: too much work",
        )
    df = study.to_dataframe()
    assert list(df["status"]) == ["ok", "failed"]
    assert df["error"].iloc[1] == "CVode error: too much work"
    assert np.isnan(df["v_ss"].iloc[1])


def test_status_must_be_ok_or_failed(bank, path):
    study = Study(path, bank)
    with pytest.raises(ValueError, match="status"):
        study.add(bank.sample(seed=0), {}, status="maybe")


def test_outputs_must_match_the_number_of_sets(bank, path):
    study = Study(path, bank)
    with pytest.raises(ValueError, match="2 parameter sets but 1 output"):
        study.add(bank.sample(2, seed=0), [{"v_ss": 0.0}])


def test_an_output_may_not_reuse_a_column_name(bank, path):
    study = Study(path, bank)
    for name in ["g_leak", "status", "g_dend[0]"]:
        with pytest.raises(ValueError, match="column"):
            study.add(bank.sample(seed=0), {name: 1.0})


def test_outputs_that_differ_between_batches_are_combined(bank, path):
    with Study(path, bank) as study:
        study.add(bank.sample(seed=0), {"v_ss": -0.07})
        study.flush()
        study.add(bank.sample(seed=1), {"rate_Hz": 4.0})
    df = study.to_dataframe()
    assert np.isnan(df["rate_Hz"].iloc[0]) and np.isnan(df["v_ss"].iloc[1])


def test_unflushed_rows_are_read_back_but_not_on_disk(bank, path):
    study = Study(path, bank, flush_every=1000)
    study.add(bank.sample(3, seed=0), [{"v_ss": 0.0}] * 3)
    assert len(study.to_dataframe()) == 3
    assert len(Study(path, bank).to_dataframe()) == 0
    study.flush()
    assert len(Study(path, bank).to_dataframe()) == 3


def test_rows_are_written_after_flush_every_rows(bank, path):
    study = Study(path, bank, flush_every=2)
    study.add(bank.sample(seed=0), {"v_ss": 0.0})
    assert len(Study(path, bank).to_dataframe()) == 0
    study.add(bank.sample(seed=1), {"v_ss": 0.0})
    assert len(Study(path, bank).to_dataframe()) == 2


def test_the_context_manager_flushes_when_the_block_raises(bank, path):
    with pytest.raises(RuntimeError), Study(path, bank) as study:
        study.add(bank.sample(seed=0), {"v_ss": 0.0})
        raise RuntimeError("the simulator crashed")
    assert len(Study(path, bank).to_dataframe()) == 1


def test_an_empty_study_gives_an_empty_frame_with_the_bank_columns(bank, path):
    df = Study(path, bank).to_dataframe()
    assert len(df) == 0
    assert {"run_id", "g_leak", "g_dend[1]", "status"} <= set(df.columns)


# ------------------------------------------------------------- run records


def test_rows_carry_the_run_id_of_their_record(bank, path):
    record = RunRecord.capture(seed=0, bank=bank, tags={"cell": "CA1"})
    with Study(path, bank) as study:
        study.add(bank.sample(2, seed=0), [{"v_ss": 0.0}] * 2, record=record)
    assert set(study.to_dataframe()["run_id"]) == {record.run_id}
    assert Study(path).runs() == [record]


def test_without_a_record_the_study_captures_one(bank, path):
    with Study(path, bank) as study:
        study.add(bank.sample(seed=0), {"v_ss": 0.0})
        study.add(bank.sample(seed=1), {"v_ss": 0.0})
    (record,) = study.runs()
    assert record.bank == bank.to_dict()
    assert set(study.to_dataframe()["run_id"]) == {record.run_id}


def test_rows_of_one_run_are_numbered_in_order(bank, path):
    record = RunRecord.capture()
    with Study(path, bank) as study:
        study.add(bank.sample(2, seed=0), [{}] * 2, record=record)
        study.add(bank.sample(seed=1), {}, record=record)
    assert list(study.to_dataframe()["row"]) == [0, 1, 2]


def test_the_row_index_can_be_given(bank, path):
    with Study(path, bank) as study:
        study.add(bank.sample(2, seed=0), [{}] * 2, row=[10, 4])
    assert list(study.to_dataframe()["row"]) == [10, 4]


def test_runs_are_listed_in_start_order(bank, path):
    first, second = RunRecord.capture(seed=1), RunRecord.capture(seed=2)
    with Study(path, bank) as study:
        study.add(bank.sample(seed=0), {}, record=second)
        study.add(bank.sample(seed=0), {}, record=first)
    assert [r.seed for r in study.runs()] == [1, 2]


# ---------------------------------------------------------- opening a study


def test_study_json_describes_the_folder(bank, path):
    Study(path, bank)
    meta = json.loads((path / "study.json").read_text())
    assert meta["bank"] == bank.to_dict()
    assert meta["jscip"]
    assert meta["created_at"]


def test_reopening_with_the_same_bank_appends(bank, path):
    with Study(path, bank) as study:
        study.add(bank.sample(seed=0), {})
    with Study(path, neuron_bank()) as study:
        study.add(bank.sample(seed=1), {})
    assert len(Study(path).to_dataframe()) == 2


def test_opening_without_a_bank_loads_the_saved_one(bank, path):
    Study(path, bank)
    assert Study(path).bank.to_dict() == bank.to_dict()


def test_a_new_study_needs_a_bank(path):
    with pytest.raises(ValueError, match="bank"):
        Study(path)


def test_a_different_bank_is_refused(bank, path):
    Study(path, bank)
    other = neuron_bank()
    other.parameters["C_m"] = IndependentScalarParameter(2e-10)
    with pytest.raises(ValueError, match="allow_bank_change"):
        Study(path, other)


def test_a_different_bank_is_accepted_when_allowed(bank, path):
    with Study(path, bank) as study:
        study.add(bank.sample(seed=0), {})
    other = neuron_bank()
    other.parameters["C_m"] = IndependentScalarParameter(2e-10)
    with Study(path, other, allow_bank_change=True) as study:
        study.add(other.sample(seed=0), {})
    assert list(study.to_dataframe()["C_m"]) == [1e-10, 2e-10]
    # The new bank is now the study's bank.
    assert Study(path).bank.to_dict() == other.to_dict()
    Study(path, other)


# -------------------------------------------------------------- resuming


def test_done_marks_sets_already_evaluated(bank, path):
    design = bank.sample(6, seed=0)
    with Study(path, bank) as study:
        study.add(design.iloc[:4], [{}] * 4)
    mask = Study(path, bank).done(design)
    assert list(mask) == [True, True, True, True, False, False]


def test_done_tolerates_float_round_off(bank, path):
    design = bank.sample(2, seed=0)
    with Study(path, bank) as study:
        study.add(design.iloc[[0]], {})
    nudged = design.copy()
    nudged["g_leak"] *= 1 + 1e-13
    assert list(study.done(nudged)) == [True, False]
    nudged["g_leak"] *= 1 + 1e-6
    assert list(study.done(nudged)) == [False, False]


def test_done_works_for_tiny_si_values(path):
    """Conductances near 1e-12 S must not all look equal."""
    tiny = ParameterBank(
        {
            "g": IndependentScalarParameter(
                1e-12, is_sampled=True, range=(1e-13, 1e-11), scale="log"
            )
        }
    )
    with Study(path, tiny) as study:
        study.add(pd.DataFrame({"g": [1e-12]}), {})
    assert list(study.done(pd.DataFrame({"g": [1e-12, 1.1e-12]}))) == [True, False]


def test_failed_sets_are_not_done_unless_asked(bank, path):
    design = bank.sample(2, seed=0)
    with Study(path, bank) as study:
        study.add(design.iloc[[0]], {})
        study.add(design.iloc[[1]], None, status="failed", error="boom")
    assert list(study.done(design)) == [True, False]
    assert list(study.done(design, include_failed=True)) == [True, True]


def test_done_accepts_a_parameter_set_a_list_and_an_array(bank, path):
    design = bank.sample(2, seed=0)
    with Study(path, bank) as study:
        study.add(design.iloc[[0]], {})
    first = ParameterSet(design.iloc[0])
    assert list(study.done([bank.sample(seed=9), first])) == [False, True]
    assert list(study.done(design.iloc[0])) == [True]  # a row from iterrows
    assert list(study.done(bank.to_array(design))) == [True, False]


def test_resume_after_a_crash(bank, path):
    """The pattern the user guide shows."""
    design = bank.sample(5, seed=0)

    def run(stop_after=None):
        with Study(path, bank, flush_every=1) as study:
            todo = design[~study.done(design)]
            for i, (_, ps) in enumerate(todo.iterrows()):
                if i == stop_after:
                    raise KeyboardInterrupt
                study.add(ps, simulate(ps))

    with pytest.raises(KeyboardInterrupt):
        run(stop_after=3)
    assert len(Study(path).to_dataframe()) == 3
    run()
    df = Study(path).to_dataframe()
    assert len(df) == 5
    np.testing.assert_array_equal(np.sort(df["g_leak"]), np.sort(design["g_leak"]))


# ----------------------------------------------------------------- merging


def test_merge_two_machines(bank, tmp_path):
    a, b = Study(tmp_path / "a", bank), Study(tmp_path / "b", bank)
    with a:
        a.add(bank.sample(2, seed=0), [{"v_ss": 1.0}] * 2)
    with b:
        b.add(bank.sample(3, seed=1), [{"v_ss": 2.0}] * 3)
    merged = Study.merge(a, tmp_path / "b", into=tmp_path / "all")
    df = merged.to_dataframe()
    assert len(df) == 5
    assert len(merged.runs()) == 2
    assert len(Study(tmp_path / "all").to_dataframe()) == 5


def test_merging_again_does_not_duplicate_rows(bank, tmp_path):
    with Study(tmp_path / "a", bank) as a:
        a.add(bank.sample(2, seed=0), [{}] * 2)
    with Study(tmp_path / "b", bank) as b:
        b.add(bank.sample(seed=1), {})
    Study.merge(a, b, into=tmp_path / "all")
    merged = Study.merge(tmp_path / "all", a, b, into=tmp_path / "all")
    assert len(merged.to_dataframe()) == 3


def test_merging_different_banks_is_refused(bank, tmp_path):
    other = neuron_bank()
    other.parameters["C_m"] = IndependentScalarParameter(2e-10)
    Study(tmp_path / "a", bank)
    Study(tmp_path / "b", other)
    with pytest.raises(ValueError, match="allow_bank_change"):
        Study.merge(tmp_path / "a", tmp_path / "b", into=tmp_path / "all")


# --------------------------------------------------------- parallel writers


def test_threads_can_share_one_study(bank, path):
    study = Study(path, bank, flush_every=3)

    def work(seed):
        for k in range(10):
            study.add(bank.sample(seed=seed * 100 + k), {"v_ss": float(seed)})

    threads = [threading.Thread(target=work, args=(s,)) for s in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    study.flush()
    assert len(Study(path).to_dataframe()) == 40


def _worker(study, seed):
    """Runs in another process: a pickled study writes its own files."""
    with study:
        bank = study.bank
        for k in range(5):
            study.add(bank.sample(seed=seed * 10 + k), {"worker": seed})
    return seed


def test_processes_each_write_their_own_files(bank, path):
    study = Study(path, bank)
    with ProcessPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(_worker, [study] * 3, range(3))) == [0, 1, 2]
    df = Study(path).to_dataframe()
    assert len(df) == 15
    assert sorted(df["worker"].value_counts()) == [5, 5, 5]


def test_a_pickled_study_starts_with_an_empty_buffer(bank, path):
    study = Study(path, bank, flush_every=100)
    study.add(bank.sample(seed=0), {})
    copy = pickle.loads(pickle.dumps(study))
    assert len(copy.to_dataframe()) == 0
    assert len(study.to_dataframe()) == 1
