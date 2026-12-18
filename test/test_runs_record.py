"""RunRecord: what produced a run, captured once and saved as JSON."""

import json
import subprocess
import sys
import uuid
from datetime import datetime

import numpy as np
import pytest

import jscip
from jscip import IndependentScalarParameter, ParameterBank
from jscip.runs import RunRecord


@pytest.fixture
def bank():
    return ParameterBank(
        {
            "g_Na": IndependentScalarParameter(
                0.12, is_sampled=True, range=(0.05, 0.2), scale="log"
            ),
            "C_m": IndependentScalarParameter(1e-6),
        }
    )


def git(path, *args):
    subprocess.run(
        ["git", "-C", str(path), *args],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "repo"
    path.mkdir()
    git(path, "init", "-q")
    git(path, "config", "user.email", "test@example.com")
    git(path, "config", "user.name", "Test")
    (path / "model.py").write_text("x = 1\n")
    git(path, "add", "model.py")
    git(path, "commit", "-q", "-m", "first")
    return path


def test_capture_describes_the_environment(bank):
    record = RunRecord.capture(seed=7, bank=bank, tags={"cell": "CA1"})
    uuid.UUID(record.run_id)
    assert record.seed == 7
    assert datetime.fromisoformat(record.started_at).utcoffset().total_seconds() == 0
    assert record.host
    assert record.python == sys.version.split()[0]
    assert record.packages["jscip"] == jscip.__version__
    assert record.packages["numpy"] == np.__version__
    assert set(record.packages) >= {"jscip", "numpy", "scipy", "pandas"}
    assert record.bank == bank.to_dict()
    assert record.tags == {"cell": "CA1"}


def test_each_capture_is_a_new_run():
    assert RunRecord.capture().run_id != RunRecord.capture().run_id


def test_a_numpy_seed_is_stored_as_an_int():
    record = RunRecord.capture(seed=np.int64(3))
    assert record.seed == 3 and type(record.seed) is int


def test_extra_packages_are_recorded_and_missing_ones_are_none():
    record = RunRecord.capture(packages=["pytest", "no-such-package-xyz"])
    assert record.packages["pytest"] == pytest.__version__
    assert record.packages["no-such-package-xyz"] is None


def test_git_commit_of_a_clean_repo(repo):
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    record = RunRecord.capture(repo=repo)
    assert record.git_commit == head
    assert record.git_dirty is False


def test_uncommitted_changes_mark_the_repo_dirty(repo):
    (repo / "model.py").write_text("x = 2\n")
    assert RunRecord.capture(repo=repo).git_dirty is True


def test_a_folder_outside_git_gives_none(tmp_path):
    record = RunRecord.capture(repo=tmp_path)
    assert record.git_commit is None
    assert record.git_dirty is None


def test_a_missing_folder_does_not_raise(tmp_path):
    record = RunRecord.capture(repo=tmp_path / "nope")
    assert record.git_commit is None


def test_json_round_trip(bank, repo):
    record = RunRecord.capture(seed=1, bank=bank, repo=repo, tags={"n": [1, 2]})
    text = record.to_json()
    json.loads(text)  # plain JSON
    assert RunRecord.from_json(text) == record
    assert RunRecord.from_dict(record.to_dict()) == record


def test_unknown_keys_from_a_newer_version_are_ignored():
    data = RunRecord.capture().to_dict()
    data["added_later"] = 1
    assert RunRecord.from_dict(data).run_id == data["run_id"]


def test_a_bank_with_python_callables_is_saved_without_them(bank):
    bank.add_constraint(lambda ps: ps["g_Na"] > 0)
    record = RunRecord.capture(bank=bank)
    assert record.bank == bank.to_dict(callables="skip")


def test_records_are_frozen():
    record = RunRecord.capture()
    with pytest.raises(AttributeError):
        record.seed = 2


def test_records_work_without_pyarrow_and_a_study_says_how_to_get_it(
    bank, tmp_path, monkeypatch
):
    from jscip.runs import Study

    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    assert RunRecord.capture(bank=bank).bank == bank.to_dict()
    with pytest.raises(ImportError, match=r"jscip\[store\]"):
        Study(tmp_path / "study", bank)


def test_untracked_files_are_recorded_apart_from_dirty(repo):
    (repo / "fit.py").write_text("print('new script')\n")
    record = RunRecord.capture(repo=repo)
    assert record.git_dirty is False
    assert record.git_untracked is True
    assert RunRecord.capture(repo=repo.parent).git_untracked is None


def test_a_clean_repo_has_no_untracked_files(repo):
    assert RunRecord.capture(repo=repo).git_untracked is False


def test_records_hash_by_run_id():
    record = RunRecord.capture(tags={"cell": "CA1"})
    assert {record: 1}[RunRecord.from_dict(record.to_dict())] == 1


def test_tags_must_be_json_compatible():
    with pytest.raises(ValueError, match="JSON"):
        RunRecord.capture(tags={"x": object()})
