"""Study: a folder of evaluated parameter sets, their outputs and run records.

Layout of a study folder::

    fit-ca1/
        study.json              the bank (as a dict), jscip version, created time
        runs/<run_id>.json      one RunRecord per run
        rows/<name>.parquet     one file per flush; names never repeat

Every writer, in any thread or process, writes whole files under a name of its
own and renames them into place, so writers never share a file and a reader
never sees half a file. Reading concatenates the files.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .._install import install_hint
from ..bank import ParameterBank
from ..parameter_set import ParameterSet
from .record import RunRecord, bank_dict

#: Columns every row has, besides the bank's and the outputs.
LEAD = ("run_id", "row")
TAIL = ("status", "error", "wall_time")
STATUSES = ("ok", "failed")
FORMAT = "jscip.Study"
_DONE_CHUNK = 4_000_000  # elements compared at once in ``done``


def _arrow() -> tuple[Any, Any]:
    """Import pyarrow, or say how to install it."""
    try:
        import pyarrow
        import pyarrow.parquet
    except ModuleNotFoundError as e:
        raise ImportError(
            f"A Study saves its rows with pyarrow. Install it with "
            f"{install_hint('store')}"
        ) from e
    return pyarrow, pyarrow.parquet


def _write_atomic(path: Path, write: Any) -> None:
    """Write through ``write(tmp_path)``, then move the file into place."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    text = json.dumps(data, indent=2)
    _write_atomic(path, lambda p: p.write_text(text, encoding="utf-8"))


def _normal(data: Any) -> Any:
    """``data`` as it reads back from JSON, so dicts compare reliably."""
    return json.loads(json.dumps(data))


def _broadcast(value: Any, n: int, what: str) -> list[Any]:
    """One value per row: a scalar repeats, a sequence must have length n."""
    if isinstance(value, (str, bytes)) or not isinstance(
        value, (Sequence, np.ndarray, pd.Series)
    ):
        return [value] * n
    values = list(value)
    if len(values) != n:
        raise ValueError(f"Got {n} parameter sets but {len(values)} {what}.")
    return values


def _as_sets(params: Any) -> Any:
    """Accept a plain ``Series`` (a row from ``iterrows``) as one set."""
    if isinstance(params, pd.Series) and not isinstance(params, ParameterSet):
        return ParameterSet(params)
    return params


def _cell(value: Any) -> Any:
    """An output value as it is stored: arrays of 2+ dims become nested lists."""
    if isinstance(value, np.ndarray):
        return (
            value.item()
            if value.ndim == 0
            else (value if value.ndim == 1 else value.tolist())
        )
    if isinstance(value, np.generic):
        return value.item()
    return value


class Study:
    """A folder that keeps every evaluated parameter set with its outputs.

    Each row holds a parameter set (every bank column, vector components as
    ``name[i]`` like :attr:`~jscip.ParameterBank.dim_names`), the outputs of
    the model (numbers as columns, arrays such as voltage traces as list
    columns), a ``status`` (``"ok"`` or ``"failed"``), the ``error`` text,
    the ``wall_time`` in seconds, the ``run_id`` of the :class:`RunRecord`
    that produced it and its ``row`` index in that run.

    Rows are buffered and written to a new Parquet file by :meth:`flush`,
    which runs every ``flush_every`` rows, ``flush_seconds`` after the first
    unwritten row, and when a ``with`` block ends (even by an exception).

    Several writers can add to one study at once. Threads can share one
    ``Study``. Each process should own its own: open ``Study(path)`` in the
    worker, or send it a pickled ``Study``, which arrives with an empty
    buffer and keeps the sender's run. Writers never share a file.

    Args:
        path: The study's folder. It is created if needed.
        bank: The bank the parameter sets come from. Needed to create a
            study; when opening one it may be left out, and the saved bank
            is loaded (without any Python callables it had).
        allow_bank_change: Opening a study with a bank that differs from the
            saved one raises ``ValueError``, so results of two different
            models are not mixed by mistake. Pass True to switch the study
            to the new bank; the old one is kept in ``study.json`` under
            ``previous_banks``.
        flush_every: Write the buffered rows once this many are waiting.
            Use 1 when each evaluation is slow, so a crash loses nothing.
        flush_seconds: Also write them once the oldest has waited this long
            (checked when rows are added). None turns this off.

    Example::

        with Study("runs/fit-ca1", bank) as study:
            todo = design[~study.done(design)]
            for _, ps in todo.iterrows():
                study.add(ps, simulate(ps))
        df = study.to_dataframe()
    """

    def __init__(
        self,
        path: str | Path,
        bank: ParameterBank | None = None,
        *,
        allow_bank_change: bool = False,
        flush_every: int = 100,
        flush_seconds: float | None = 60.0,
    ) -> None:
        _arrow()
        if not isinstance(flush_every, int) or flush_every < 1:
            raise ValueError("flush_every must be a positive integer.")
        self._path = Path(path)
        self._flush_every = flush_every
        self._flush_seconds = flush_seconds
        self._bank = self._open(bank, allow_bank_change)
        self._param_columns = self._columns_of(self._bank)
        clash = set(self._param_columns) & {*LEAD, *TAIL}
        if clash:
            raise ValueError(f"Bank parameters use reserved column names {clash}.")
        self._lock = threading.Lock()
        self._buffer: list[pd.DataFrame] = []
        self._buffered_rows = 0
        self._oldest: float | None = None
        self._record: RunRecord | None = None
        self._saved_runs: set[str] = set()
        self._next_row: dict[str, int] = {}

    # ----------------------------------------------------------- opening

    def _open(self, bank: ParameterBank | None, allow_change: bool) -> ParameterBank:
        meta_path = self._path / "study.json"
        if not meta_path.exists():
            if bank is None:
                raise ValueError(
                    f"No study at {self._path}; pass a bank to create one."
                )
            from .. import __version__

            for sub in ("rows", "runs"):
                (self._path / sub).mkdir(parents=True, exist_ok=True)
            _write_json(
                meta_path,
                {
                    "format": FORMAT,
                    "version": 1,
                    "jscip": __version__,
                    "created_at": datetime.now(UTC).isoformat(),
                    "bank": bank_dict(bank),
                },
            )
            return bank
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for sub in ("rows", "runs"):
            (self._path / sub).mkdir(exist_ok=True)
        if bank is None:
            return ParameterBank.from_dict(meta["bank"])
        new = bank_dict(bank)
        if _normal(new) != _normal(meta["bank"]):
            if not allow_change:
                raise ValueError(
                    f"The bank differs from the one saved in {meta_path}. "
                    "Results of different banks are kept apart; use a new "
                    "folder, or pass allow_bank_change=True to switch this "
                    "study to the new bank."
                )
            meta.setdefault("previous_banks", []).append(meta["bank"])
            meta["bank"] = new
            _write_json(meta_path, meta)
        return bank

    @staticmethod
    def _columns_of(bank: ParameterBank) -> list[str]:
        """Flat column names of the bank, vectors element by element."""
        try:
            defaults = bank.get_default_values(return_array=False)
        except Exception:  # a derived value may not compute at the defaults
            defaults = {}
        out: list[str] = []
        for name in bank.names:
            value = defaults.get(name) if name in defaults else None
            if value is not None and np.ndim(value) >= 1:
                out.extend(f"{name}[{i}]" for i in range(np.size(value)))
            else:
                out.append(name)
        return out

    @property
    def path(self) -> Path:
        """The study's folder."""
        return self._path

    @property
    def bank(self) -> ParameterBank:
        """The bank the study's parameter sets come from."""
        return self._bank

    def __repr__(self) -> str:
        return f"Study({str(self._path)!r})"

    def __enter__(self) -> Study:
        return self

    def __exit__(self, *exc: object) -> None:
        self.flush()

    def __getstate__(self) -> dict[str, Any]:
        with self._lock:
            self._default_record()  # so every copy adds to the same run
            state = self.__dict__.copy()
        for key in ("_lock", "_buffer"):
            del state[key]
        state.update(_buffered_rows=0, _oldest=None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()
        self._buffer = []

    # ------------------------------------------------------------ writing

    def _default_record(self) -> RunRecord:
        if self._record is None:
            self._record = RunRecord.capture(bank=self._bank)
        return self._record

    def _param_frame(self, params: Any) -> pd.DataFrame:
        """Full parameter sets, flat: given values kept, the rest computed."""
        params = _as_sets(params)
        if isinstance(params, ParameterSet):
            given = pd.DataFrame([params.to_dict()])
        elif isinstance(params, list):
            given = pd.DataFrame([ps.to_dict() for ps in params])
        elif isinstance(params, pd.DataFrame):
            given = params.reset_index(drop=True)
        elif isinstance(params, np.ndarray):
            given = pd.DataFrame()
        else:
            raise ValueError(
                "params must be a ParameterSet, a list of them, a DataFrame "
                "or an array of sampled values."
            )
        full = self._bank.array_to_dataframe(np.atleast_2d(self._bank.to_array(params)))
        cols: dict[str, Any] = {}
        for name in self._bank.names:
            column = given[name] if name in given.columns else full[name]
            values = list(column)
            if values and np.ndim(values[0]) >= 1:
                stacked = np.stack([np.asarray(v) for v in values])
                for i in range(stacked.shape[1]):
                    cols[f"{name}[{i}]"] = stacked[:, i]
            else:
                cols[name] = np.asarray(values) if values else full[name].to_numpy()
        return pd.DataFrame(cols)

    def _output_frame(self, outputs: Any, n: int, taken: set[str]) -> pd.DataFrame:
        if outputs is None:
            rows: list[Any] = [{}] * n
        elif isinstance(outputs, pd.DataFrame):
            rows = outputs.to_dict("records")
        elif isinstance(outputs, dict):
            rows = [outputs]
        else:
            rows = list(outputs)
        if len(rows) != n:
            raise ValueError(f"Got {n} parameter sets but {len(rows)} outputs.")
        names: dict[str, None] = {}
        for r in rows:
            names.update(dict.fromkeys(r or {}))
        for key in names:
            if key in taken:
                raise ValueError(
                    f"Output {key!r} has the name of a parameter or bookkeeping "
                    "column; rename it."
                )
        return pd.DataFrame(
            {k: [_cell((r or {}).get(k)) for r in rows] for k in names},
            index=range(n),
        )

    def add(
        self,
        params: Any,
        outputs: Any = None,
        record: RunRecord | None = None,
        status: str | Sequence[str] = "ok",
        error: str | None | Sequence[str | None] = None,
        wall_time: float | None | Sequence[float | None] = None,
        row: int | Sequence[int] | None = None,
    ) -> None:
        """Add evaluated parameter sets with their outputs.

        Args:
            params: A ``ParameterSet`` (or a row from ``df.iterrows()``), a
                list of them, a ``DataFrame`` (as ``bank.sample(n)`` gives)
                or an array of sampled values.
                Missing fixed and derived values are filled in by the bank.
            outputs: The model's outputs: a dict for one set, or a list of
                dicts (or a ``DataFrame``) with one entry per set. Numbers
                become columns; arrays, such as a voltage trace, become list
                columns. None (or an empty dict) for a set that has none.
            record: The run these rows belong to. Without one, the study
                captures a :class:`RunRecord` the first time and reuses it.
            status: ``"ok"`` or ``"failed"``, for all rows or one per row.
            error: The error text of a failed evaluation.
            wall_time: Seconds the evaluation took.
            row: Index of each set in its run, such as its position in the
                design. Defaults to counting this writer's rows of the run.
        """
        frame = self._param_frame(params)
        n = len(frame)
        statuses = _broadcast(status, n, "statuses")
        bad = set(statuses) - set(STATUSES)
        if bad:
            raise ValueError(f"status must be 'ok' or 'failed', not {bad}.")
        errors = _broadcast(error, n, "errors")
        times = _broadcast(wall_time, n, "wall times")
        taken = {*LEAD, *TAIL, *self._bank.names, *frame.columns}
        out = self._output_frame(outputs, n, taken)
        with self._lock:
            record = record or self._default_record()
            self._save_record(record)
            if row is None:
                start = self._next_row.get(record.run_id, 0)
                rows = list(range(start, start + n))
            else:
                rows = [int(r) for r in _broadcast(row, n, "row indices")]
            self._next_row[record.run_id] = max(
                self._next_row.get(record.run_id, 0), max(rows, default=-1) + 1
            )
            lead = pd.DataFrame({"run_id": [record.run_id] * n, "row": rows})
            tail = pd.DataFrame(
                {
                    "status": statuses,
                    "error": pd.Series(errors, dtype=object),
                    "wall_time": pd.Series(times, dtype=float),
                }
            )
            batch = pd.concat([lead, frame, out, tail], axis=1)
            self._buffer.append(batch)
            self._buffered_rows += n
            if self._oldest is None:
                self._oldest = time.monotonic()
            due = self._buffered_rows >= self._flush_every or (
                self._flush_seconds is not None
                and time.monotonic() - self._oldest >= self._flush_seconds
            )
            if due:
                self._flush_locked()

    def _save_record(self, record: RunRecord) -> None:
        if record.run_id in self._saved_runs:
            return
        path = self._path / "runs" / f"{record.run_id}.json"
        if not path.exists():
            _write_json(path, record.to_dict())
        self._saved_runs.add(record.run_id)

    def flush(self) -> None:
        """Write the buffered rows to a new Parquet file."""
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        if not self._buffer:
            return
        pa, pq = _arrow()
        frame = _concat(self._buffer)
        table = pa.Table.from_pandas(frame, preserve_index=False)
        name = f"{time.time_ns():020d}-{os.getpid()}-{uuid.uuid4().hex[:8]}.parquet"
        _write_atomic(
            self._path / "rows" / name, lambda p: pq.write_table(table, str(p))
        )
        self._buffer = []
        self._buffered_rows = 0
        self._oldest = None

    # ------------------------------------------------------------ reading

    def _row_files(self) -> list[Path]:
        return sorted((self._path / "rows").glob("*.parquet"))

    def to_dataframe(self) -> pd.DataFrame:
        """Every row of the study as one ``DataFrame``.

        Rows come in the order they were written. Rows this ``Study`` holds
        in its buffer are included; rows other writers have not flushed yet
        are not. Columns: ``run_id``, ``row``, the bank's columns, the
        outputs, then ``status``, ``error`` and ``wall_time``.
        """
        _, pq = _arrow()
        frames = [pq.read_table(str(f)).to_pandas() for f in self._row_files()]
        with self._lock:
            frames.extend(b.copy() for b in self._buffer)
        if not frames:
            return pd.DataFrame(columns=[*LEAD, *self._param_columns, *TAIL])
        df = _concat(frames)
        front = [*LEAD, *(c for c in self._param_columns if c in df.columns)]
        back = [c for c in TAIL if c in df.columns]
        middle = [c for c in df.columns if c not in front and c not in back]
        return df[front + middle + back]

    def runs(self) -> list[RunRecord]:
        """The study's run records, in the order the runs started."""
        records = [RunRecord.from_json(p) for p in (self._path / "runs").glob("*.json")]
        return sorted(records, key=lambda r: (r.started_at, r.run_id))

    def done(
        self, params: Any, include_failed: bool = False, rtol: float = 1e-9
    ) -> np.ndarray:
        """Which of ``params`` the study already has, to resume a run.

        Sets are compared on their sampled values (``bank.dim_names``), each
        within a relative tolerance, so values that went through a file or a
        unit-cube round trip still match. Tiny SI values (1e-12 S) are
        compared relative to their size, not to zero.

        Args:
            params: A ``ParameterSet``, a list of them, a ``DataFrame`` or an
                array of sampled values.
            include_failed: Count failed evaluations as done, so they are
                not tried again. By default only ``"ok"`` rows count.
            rtol: Relative tolerance of each value.

        Returns:
            A boolean array with one entry per set: ``design[~study.done(design)]``
            is what is left to run.
        """
        query = np.atleast_2d(self._bank.to_array(_as_sets(params))).astype(float)
        df = self.to_dataframe()
        keep = df["status"].isin(STATUSES if include_failed else ["ok"])
        stored = (
            df.loc[keep].reindex(columns=self._bank.dim_names).to_numpy(dtype=float)
        )
        seen = {tuple(r) for r in stored}
        mask = np.array([tuple(q) in seen for q in query], dtype=bool)
        todo = np.flatnonzero(~mask)
        if len(stored) and len(todo):
            step = max(1, _DONE_CHUNK // max(1, stored.size))
            for start in range(0, len(todo), step):
                idx = todo[start : start + step]
                q = query[idx][:, None, :]
                close = np.abs(q - stored) <= rtol * np.maximum(
                    np.abs(q), np.abs(stored)
                )
                mask[idx] = close.all(axis=2).any(axis=1)
        return mask

    # ------------------------------------------------------------ merging

    @classmethod
    def merge(
        cls,
        *studies: Study | str | Path,
        into: str | Path,
        allow_bank_change: bool = False,
    ) -> Study:
        """Combine studies, such as those of two machines, into one folder.

        Rows and run records are copied; files already in ``into`` (from an
        earlier merge) are not copied again, so merging twice adds nothing.
        ``into`` may be one of the studies. Buffered rows of ``Study``
        objects passed in are flushed first.

        Args:
            studies: Studies or their folders.
            into: The folder to merge into; created if needed.
            allow_bank_change: Merge studies whose banks differ. The result
                takes the bank of the last one.

        Raises:
            ValueError: The banks differ and ``allow_bank_change`` is False.
        """
        sources = [s if isinstance(s, Study) else Study(s) for s in studies]
        if not sources:
            raise ValueError("Give at least one study to merge.")
        target = Path(into)
        for src in sources:
            src.flush()
            Study(target, src.bank, allow_bank_change=allow_bank_change)
        for src in sources:
            if src.path.resolve() == target.resolve():
                continue
            for sub, pattern in (("rows", "*.parquet"), ("runs", "*.json")):
                for f in (src.path / sub).glob(pattern):
                    dest = target / sub / f.name
                    if not dest.exists():
                        _write_atomic(dest, lambda p, f=f: shutil.copyfile(f, p))
        return cls(target)


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate frames whose columns may differ, without dtype warnings."""
    columns: dict[str, None] = {}
    for f in frames:
        columns.update(dict.fromkeys(f.columns))
    # All-missing columns are put back by the reindex below.
    frames = [f.dropna(axis=1, how="all") for f in frames]
    out = pd.concat(frames, ignore_index=True)
    return out.reindex(columns=list(columns))
