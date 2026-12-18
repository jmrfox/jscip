"""RunRecord: what produced a run (seed, code version, packages, bank)."""

from __future__ import annotations

import dataclasses
import json
import logging
import operator
import platform
import socket
import subprocess
import sys
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..bank import ParameterBank

#: Packages every record lists, besides the ones passed to ``capture``.
CORE_PACKAGES = ("jscip", "numpy", "scipy", "pandas")
_GIT_TIMEOUT = 10.0


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _git(path: Path, *args: str) -> str | None:
    """Output of a git command in ``path``, or None when it fails."""
    try:
        done = subprocess.run(
            ["git", "-C", str(path), *args],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _git_state(path: Path) -> tuple[str | None, bool | None, bool | None]:
    """Commit, dirty flag and untracked flag of the repository at ``path``."""
    head = _git(path, "rev-parse", "HEAD")
    if head is None:
        return None, None, None
    status = _git(path, "status", "--porcelain")
    if status is None:
        return head.strip(), None, None
    lines = [line for line in status.splitlines() if line.strip()]
    untracked = any(line.startswith("??") for line in lines)
    dirty = any(not line.startswith("??") for line in lines)
    return head.strip(), dirty, untracked


def bank_dict(bank: ParameterBank) -> dict[str, Any]:
    """The bank as a JSON-ready dict; Python callables are left out."""
    return bank.to_dict(callables="skip")


@dataclass(frozen=True)
class RunRecord:
    """Everything needed to tell how a run was produced.

    Make one with :meth:`capture` at the start of a run. It is saved as JSON
    (:meth:`to_json`), and a :class:`~jscip.runs.Study` stores it once per
    run, next to the rows that carry its ``run_id``.

    Attributes:
        run_id: A random UUID that names the run.
        seed: The seed the run used, if any.
        started_at: When the record was captured, as a UTC ISO 8601 string.
        host: The machine's host name.
        python: The Python version, such as ``"3.12.7"``.
        platform: The operating system, as :func:`platform.platform` gives it.
        packages: Installed version of jscip, NumPy, SciPy, pandas and any
            package passed to :meth:`capture`; None when not installed.
        git_commit: The commit checked out in the code's repository, or None
            when the folder is not in a git repository (or git is missing).
        git_dirty: Whether tracked files had uncommitted changes; None when
            there is no commit.
        git_untracked: Whether the repository had files git does not track
            (and does not ignore), such as a new fitting script that the
            commit alone cannot reproduce; None when there is no commit.
        bank: The bank as :meth:`~jscip.ParameterBank.to_dict` gives it, or
            None. Python callables (functions as constraints or derived
            parameters) cannot be saved and are left out.
        tags: Free-form, JSON-compatible notes, such as the cell or protocol.

    Records compare equal when every field is equal, and hash by ``run_id``,
    so they can be dict keys and set members.
    """

    run_id: str
    seed: int | None = None
    started_at: str = ""
    host: str = ""
    python: str = ""
    platform: str = ""
    packages: dict[str, str | None] = field(default_factory=dict)
    git_commit: str | None = None
    git_dirty: bool | None = None
    git_untracked: bool | None = None
    bank: dict[str, Any] | None = None
    tags: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def capture(
        cls,
        seed: int | None = None,
        bank: ParameterBank | None = None,
        repo: str | Path | None = None,
        tags: dict[str, Any] | None = None,
        packages: Iterable[str] = (),
    ) -> RunRecord:
        """Record the current environment as a new run.

        Args:
            seed: The seed the run uses. NumPy integers are accepted.
            bank: The bank the run samples from.
            repo: A folder in the git repository of the code being run.
                Defaults to the current working directory. A folder outside
                any repository gives ``git_commit=None``; this never raises.
            tags: Free-form notes. They must be JSON-compatible (plain
                numbers, strings, lists and dicts); anything else raises
                ``ValueError`` here rather than when the record is saved.
            packages: More distributions to record the version of, such as
                ``["optuna"]`` or ``["neuron"]``.
        """
        tags = dict(tags) if tags else {}
        try:
            json.dumps(tags)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"tags must be JSON-compatible (plain numbers, strings, lists, "
                f"dicts): {e}"
            ) from e
        commit, dirty, untracked = _git_state(
            Path.cwd() if repo is None else Path(repo)
        )
        names = dict.fromkeys([*CORE_PACKAGES, *packages])
        return cls(
            run_id=str(uuid.uuid4()),
            seed=None if seed is None else operator.index(seed),
            started_at=datetime.now(UTC).isoformat(),
            host=socket.gethostname(),
            python=sys.version.split()[0],
            platform=platform.platform(),
            packages={name: _package_version(name) for name in names},
            git_commit=commit,
            git_dirty=dirty,
            git_untracked=untracked,
            bank=None if bank is None else bank_dict(bank),
            tags=tags,
        )

    def __hash__(self) -> int:
        return hash(self.run_id)

    def to_dict(self) -> dict[str, Any]:
        """The record as a JSON-compatible dict."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunRecord:
        """Rebuild a record from :meth:`to_dict` output.

        Keys this version does not know (from a newer jscip) are ignored.
        """
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - known
        if unknown:
            logging.getLogger(__name__).debug("Ignoring keys %s", sorted(unknown))
        return cls(**{k: v for k, v in data.items() if k in known})

    def to_json(self, path: str | Path | None = None) -> str:
        """The record as JSON text; also written to ``path`` if given."""
        text = json.dumps(self.to_dict(), indent=2)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, source: str | Path) -> RunRecord:
        """Load a record from JSON text or a path to a JSON file."""
        text = str(source)
        if not text.lstrip().startswith("{"):
            text = Path(source).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(text))
