"""Study: a folder of evaluated parameter sets, their outputs and run records.

Layout of a study folder::

    fit-ca1/
        study.json              the bank (as a dict), jscip version, created time
        runs/<run_id>.json      one RunRecord per run
        rows/<name>.parquet     one file per flush (or per compaction)

Every writer, in any thread or process, writes whole files under a name of its
own and renames them into place, so writers never share a file and a reader
never sees half a file. Reading concatenates the files.

Each rows file lists, in its Parquet metadata, the flushed files ("leaves")
its rows came from, with their row counts. :meth:`Study.compact` merges small
files into one; before the merged file appears it writes
``rows/<merged>.replaces``, naming the files it replaces, and readers skip
those files while the merged one exists. Merging studies uses the leaves to
copy each flushed batch exactly once.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
import warnings
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .._install import install_hint
from ..bank import ParameterBank
from ..parameter_set import ParameterSet
from ..parameters import IndependentVectorParameter
from .record import RunRecord, bank_dict

#: Columns every row has, besides the bank's and the outputs.
LEAD = ("run_id", "row")
TAIL = ("status", "error", "wall_time")
STATUSES = ("ok", "failed")
FORMAT = "jscip.Study"
#: Temporary files older than this are left over from a crash; removed.
STALE_TMP_SECONDS = 3600.0
#: ``done`` buckets values by log|x| in bins this many times ``rtol`` wide.
_BIN_RTOLS = 1024
_LEAVES_KEY = b"jscip.leaves"
_REPLACES = ".replaces"
_COMPACT_LOCK = ".compact.lock"
_READ_RETRIES = 20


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


def _arrow_errors() -> tuple[type[BaseException], ...]:
    pa, _ = _arrow()
    return (pa.ArrowException, TypeError, ValueError)


def _write_atomic(path: Path, write: Any) -> None:
    """Write through ``write(tmp_path)``, then move the file into place."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_json(path: Path, data: Any) -> None:
    text = json.dumps(data, indent=2)
    _write_atomic(path, lambda p: p.write_text(text, encoding="utf-8"))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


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


def _callables_left_out(bank: ParameterBank, saved: dict[str, Any]) -> list[str]:
    """Names of what ``bank_dict`` dropped: derived callables and constraints."""
    lost = [n for n in bank.names if n not in saved.get("parameters", {})]
    n_lost = len(bank.constraints) - len(saved.get("constraints", []))
    if n_lost > 0:
        lost.append(f"{n_lost} constraint(s)")
    return lost


def _remove_stale_tmp(folder: Path) -> None:
    """Delete temporary files a crashed writer left behind."""
    cutoff = time.time() - STALE_TMP_SECONDS
    for f in folder.glob(".*.tmp"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError:  # another process removed or holds it
            pass


def _new_name(prefix: str | None = None) -> str:
    """A rows file name no other writer uses; names sort by time."""
    stamp = prefix or f"{time.time_ns():020d}"
    return f"{stamp}-{os.getpid()}-{uuid.uuid4().hex[:8]}.parquet"


def _read_parquet(path: Path, columns: list[str] | None) -> Any:
    """One rows file as an Arrow table; only the ``columns`` it has."""
    _, pq = _arrow()
    pf = pq.ParquetFile(str(path))
    try:
        if columns is not None:
            names = set(pf.schema_arrow.names)
            columns = [c for c in columns if c in names]
        return pf.read(columns=columns)
    finally:
        pf.close()


def _leaves(table: Any, path: Path) -> list[list[Any]]:
    """The flushed batches a file's rows came from: ``[[name, rows], ...]``."""
    meta = table.schema.metadata or {}
    if _LEAVES_KEY in meta:
        return [list(x) for x in json.loads(meta[_LEAVES_KEY])]
    return [[path.name, table.num_rows]]


def _file_leaves(path: Path) -> list[list[Any]]:
    _, pq = _arrow()
    meta = pq.read_schema(str(path)).metadata or {}
    if _LEAVES_KEY in meta:
        return [list(x) for x in json.loads(meta[_LEAVES_KEY])]
    return [[path.name, pq.ParquetFile(str(path)).metadata.num_rows]]


def _groups(tables: list[Any]) -> list[list[int]]:
    """Runs of consecutive tables whose column types can be combined."""
    pa, _ = _arrow()
    groups: list[list[int]] = []
    schema = None
    for i, table in enumerate(tables):
        if schema is not None:
            try:
                schema = pa.unify_schemas(
                    [schema, table.schema], promote_options="permissive"
                )
                groups[-1].append(i)
                continue
            except _arrow_errors():
                pass
        schema = table.schema
        groups.append([i])
    return groups


def _concat_tables(tables: list[Any]) -> Any:
    pa, _ = _arrow()
    return pa.concat_tables(tables, promote_options="permissive")


def _tables_to_frames(tables: list[Any]) -> list[pd.DataFrame]:
    """Arrow tables as frames, one conversion per run of compatible tables."""
    return [
        _concat_tables([tables[i] for i in group]).to_pandas()
        for group in _groups(tables)
    ]


def _keys(x: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray]:
    """Bin of each value by sign and log|x|, and its place in the bin (0..1)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        pos = np.log(np.abs(x)) / width
    zero = x == 0
    pos[zero] = 0.0
    k = np.floor(pos)
    keys = (np.sign(x) * (k + 2.0**51)).astype(np.int64)
    keys[zero] = 0
    return keys, pos - k


def _match(query: np.ndarray, stored: np.ndarray, rtol: float) -> np.ndarray:
    """For each query row, whether some stored row equals it within ``rtol``.

    Values are binned by sign and log|x| in bins much wider than ``rtol``, so
    each query is checked only against the stored rows of its bin (and of
    the next bin, for a value close to a bin edge): about O(n + m) instead
    of comparing every pair.
    """
    mask = np.zeros(len(query), dtype=bool)
    finite_q: np.ndarray = np.isfinite(query).all(axis=1)
    stored = stored[np.isfinite(stored).all(axis=1)]
    if not len(stored) or not finite_q.any():
        return mask
    if rtol <= 0:
        seen = {r.tobytes() for r in stored}
        exact = np.array([q.tobytes() in seen for q in query], dtype=bool)
        result: np.ndarray = exact & finite_q
        return result
    width = _BIN_RTOLS * rtol
    edge = 2 * rtol / width  # how close to a bin edge a match may cross it
    skeys, _ = _keys(stored, width)
    bins: dict[bytes, list[int]] = {}
    for i, key in enumerate(skeys):
        bins.setdefault(key.tobytes(), []).append(i)
    qkeys, frac = _keys(query, width)

    def close(q: np.ndarray, s: np.ndarray) -> np.ndarray:
        ok = np.abs(s - q) <= rtol * np.maximum(np.abs(s), np.abs(q))
        return np.asarray(ok.all(axis=-1))

    # Fast path: the first stored row of each query's own bin.
    found = [bins.get(k.tobytes()) for k in qkeys]
    first = np.array([f[0] if f else -1 for f in found])
    hit = (first >= 0) & finite_q
    mask[hit] = close(query[hit], stored[first[hit]])
    # Slow path: crowded bins, and values near a bin edge.
    crowded = np.array([f is not None and len(f) > 1 for f in found], dtype=bool)
    near = ((frac < edge) | (frac > 1 - edge)) & (qkeys != 0)
    for j in np.flatnonzero(~mask & finite_q & (crowded | near.any(axis=1))):
        q, key = query[j], qkeys[j]
        step = np.sign(key)  # one bin up in |x| moves the key away from 0
        options = [(d, -step[d]) for d in np.flatnonzero(near[j] & (frac[j] < edge))]
        options += [
            (d, step[d]) for d in np.flatnonzero(near[j] & (frac[j] > 1 - edge))
        ]
        if len(options) > 6:  # too many neighbour bins: compare with all
            mask[j] = bool(close(q, stored).any())
            continue
        for bits in range(1 << len(options)):
            probe = key.copy()
            for b, (d, delta) in enumerate(options):
                if bits >> b & 1:
                    probe[d] += delta
            rows = bins.get(probe.tobytes())
            if rows and close(q, stored[rows]).any():
                mask[j] = True
                break
    return mask


class Study:
    """A folder that keeps every evaluated parameter set with its outputs.

    Each row holds a parameter set (every bank column, vector components as
    ``name[i]`` like :attr:`~jscip.ParameterBank.dim_names`), the outputs of
    the model (numbers as columns, arrays such as voltage traces as list
    columns), a ``status`` (``"ok"`` or ``"failed"``), the ``error`` text,
    the ``wall_time`` in seconds, the ``run_id`` of the :class:`RunRecord`
    that produced it and its ``row``: the set's index in its run's design,
    when ``add`` is given ``row=``, else empty (``<NA>``). ``(run_id, row)``
    identifies a row only when every writer of the run passes ``row=``.

    Rows are buffered and written to a new Parquet file by :meth:`flush`,
    which runs every ``flush_every`` rows, ``flush_seconds`` after the first
    unwritten row, and when a ``with`` block ends (even by an exception).
    Many small files slow reading down, so opening a study with more than
    ``compact_over`` of them merges them first (see :meth:`compact`).

    Several writers can add to one study at once. Threads can share one
    ``Study``. Each process should own its own: send it a pickled ``Study``,
    which arrives with an empty buffer and keeps the sender's run, or open
    ``Study(path, bank)`` in the worker and pass the same ``record=``.
    Writers never share a file.

    Args:
        path: The study's folder. It is created if needed.
        bank: The bank the parameter sets come from. Needed to create a
            study; when opening one it may be left out, and the saved bank
            is loaded. Python callables (functions used as derived
            parameters or constraints) cannot be saved: if the bank had
            any, opening without it warns, and the study can be read but
            not added to.
        allow_bank_change: Opening a study with a bank that differs from the
            saved one raises ``ValueError``, so results of two different
            models are not mixed by mistake. Pass True to switch the study
            to the new bank; the old one is kept in ``study.json`` under
            ``previous_banks``.
        flush_every: Write the buffered rows once this many are waiting.
            Use 1 when each evaluation is slow, so a crash loses nothing.
        flush_seconds: Also write them once the oldest has waited this long
            (checked only when rows are added, not while your code is
            busy elsewhere). None turns this off.
        compact_over: When the study is opened with more rows files than
            this, merge them (:meth:`compact`). None turns this off.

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
        compact_over: int | None = 64,
    ) -> None:
        _arrow()
        self._read_only: str | None = None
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
        self._buffer: list[Any] = []  # Arrow tables, one per add (or row)
        self._buffered_rows = 0
        self._oldest: float | None = None
        self._record: RunRecord | None = None
        self._saved_runs: set[str] = set()
        if compact_over is not None and len(self._listed_files()) > compact_over:
            self.compact()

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
            saved = bank_dict(bank)
            _write_json(
                meta_path,
                {
                    "format": FORMAT,
                    "version": 1,
                    "jscip": __version__,
                    "created_at": datetime.now(UTC).isoformat(),
                    "bank": saved,
                    "callables_left_out": _callables_left_out(bank, saved),
                },
            )
            return bank
        meta = _read_json(meta_path)
        for sub in ("rows", "runs"):
            (self._path / sub).mkdir(exist_ok=True)
            _remove_stale_tmp(self._path / sub)
        _remove_stale_tmp(self._path)
        if bank is None:
            lost = meta.get("callables_left_out") or []
            if lost:
                self._read_only = (
                    f"{self._path} was saved from a bank with Python callables "
                    f"({', '.join(lost)}), which cannot be saved. Open it with "
                    "Study(path, bank) to add rows."
                )
                warnings.warn(
                    f"Study {self._path}: the saved bank lacks its Python "
                    f"callables ({', '.join(lost)}); pass your bank, "
                    "Study(path, bank), to add rows or compute them.",
                    UserWarning,
                    stacklevel=3,
                )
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
            meta["callables_left_out"] = _callables_left_out(bank, new)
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
            param = bank.parameters[name]
            if isinstance(param, IndependentVectorParameter):
                out.extend(f"{name}[{i}]" for i in range(param.size))
                continue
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

    # ------------------------------------------------------------ inputs

    def _is_flat(self, labels: Any) -> bool:
        """Whether ``labels`` hold a vector as ``g[0]``, ``g[1]``... (a row)."""
        return any(
            name not in labels and f"{name}[0]" in labels for name in self._bank.names
        )

    def _normalize(self, params: Any) -> Any:
        """Rows from ``iterrows`` (also in a study's flat layout) as sets."""
        if isinstance(params, pd.Series):
            params = [params]
            single = True
        else:
            single = False
        if (
            isinstance(params, list)
            and params
            and all(isinstance(p, pd.Series) for p in params)
        ):
            if any(self._is_flat(p.index) for p in params):
                return self._unflatten(pd.DataFrame([p.to_dict() for p in params]))
            sets = [
                p if isinstance(p, ParameterSet) else ParameterSet(p) for p in params
            ]
            return sets[0] if single else sets
        if isinstance(params, pd.DataFrame):
            return self._unflatten(params)
        return params

    def _unflatten(self, df: pd.DataFrame) -> pd.DataFrame:
        """Join ``g[0]``, ``g[1]``... columns (a study's layout) into ``g``."""
        df = df.reset_index(drop=True)
        for name in self._bank.names:
            if name in df.columns or f"{name}[0]" not in df.columns:
                continue
            flat = list(_flat_names(name, df.columns))
            values = df[flat].to_numpy(dtype=float)
            df = df.drop(columns=flat)
            df[name] = pd.Series(list(values), index=df.index, dtype=object)
        return df

    def _param_frame(self, params: Any) -> pd.DataFrame:
        """Full parameter sets, flat: given values kept, the rest computed."""
        params = self._normalize(params)
        if isinstance(params, ParameterSet):
            given = pd.DataFrame([params.to_dict()])
        elif isinstance(params, list):
            given = pd.DataFrame([ps.to_dict() for ps in params])
        elif isinstance(params, pd.DataFrame):
            given = params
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

    # ------------------------------------------------------------ writing

    def _default_record(self) -> RunRecord:
        if self._record is None:
            self._record = RunRecord.capture(bank=self._bank)
        return self._record

    def add(
        self,
        params: Any,
        outputs: Any = None,
        record: RunRecord | None = None,
        status: str | Sequence[str] = "ok",
        error: str | None | Sequence[str | None] = None,
        wall_time: float | None | Sequence[float | None] = None,
        row: int | None | Sequence[int | None] = None,
    ) -> None:
        """Add evaluated parameter sets with their outputs.

        Args:
            params: A ``ParameterSet`` (or a row from ``df.iterrows()``,
                also of a study's own frame), a list of them, a
                ``DataFrame`` (as ``bank.sample(n)`` or
                :meth:`to_dataframe` gives) or an array of sampled values.
                Missing fixed and derived values are filled in by the bank.
            outputs: The model's outputs: a dict for one set, or a list of
                dicts (or a ``DataFrame``) with one entry per set. Numbers
                and text become columns; arrays, such as a voltage trace,
                become list columns. None (or an empty dict) for a set that
                has none. An output may change type from set to set, such
                as a number when the model works and a message when it
                doesn't.
            record: The run these rows belong to. Without one, the study
                captures a :class:`RunRecord` the first time and reuses it.
            status: ``"ok"`` or ``"failed"``, for all rows or one per row.
            error: The error text of a failed evaluation.
            wall_time: Seconds the evaluation took.
            row: Index of each set in its run's design. Pass it whenever
                you know it, such as the design index: only then does
                ``(run_id, row)`` identify a row. Left empty (``<NA>``) when
                not given, or for a None in the list.

        Raises:
            ValueError: An input is malformed, an output has a column's
                name or cannot be stored (nothing is added then), or the
                study was opened without the Python callables of its bank.
        """
        if self._read_only:
            raise ValueError(self._read_only)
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
        rows = pd.array(
            [
                None if r is None or pd.isna(r) else int(r)
                for r in _broadcast(row, n, "row indices")
            ],
            dtype="Int64",
        )
        tail = pd.DataFrame(
            {
                "status": statuses,
                "error": pd.Series(errors, dtype=object),
                "wall_time": pd.Series(times, dtype=float),
            }
        )
        with self._lock:
            record = record or self._default_record()
            lead = pd.DataFrame({"run_id": [record.run_id] * n, "row": rows})
            batch = pd.concat([lead, frame, out, tail], axis=1)
            tables = _to_tables(batch, out.columns)
            self._save_record(record)
            self._buffer.extend(tables)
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
        # Batches whose column types can't be combined (a number in one,
        # text in another) go to separate files. Each batch leaves the
        # buffer as soon as its file is in place, so a failed write never
        # writes a batch twice.
        while self._buffer:
            size = len(_groups(self._buffer)[0])
            table = _concat_tables(self._buffer[:size])
            self._write_rows(table)
            del self._buffer[:size]
            self._buffered_rows -= table.num_rows
        self._buffered_rows = 0
        self._oldest = None

    def _write_rows(
        self, table: Any, leaves: list[list[Any]] | None = None, name: str | None = None
    ) -> str:
        """Write a rows file atomically; it lists the leaves it holds."""
        _, pq = _arrow()
        name = name or _new_name()
        leaves = leaves or [[name, table.num_rows]]
        table = table.replace_schema_metadata({_LEAVES_KEY: json.dumps(leaves)})
        _write_atomic(
            self._path / "rows" / name, lambda p: pq.write_table(table, str(p))
        )
        return name

    # --------------------------------------------------------- compaction

    def _listed_files(self) -> list[Path]:
        """The rows files to read: those a merged file replaces are skipped."""
        rows = self._path / "rows"
        files = sorted(rows.glob("*.parquet"))
        present = {f.name for f in files}
        replaced: set[str] = set()
        for side in rows.glob(f"*.parquet{_REPLACES}"):
            if side.name[: -len(_REPLACES)] in present:
                try:
                    replaced.update(_read_json(side))
                except (OSError, ValueError):
                    pass  # just finished: its files are gone, a read retries
        return [f for f in files if f.name not in replaced]

    def _compact_lock(self) -> Path | None:
        """Take the folder's compaction lock, or None if another holds it."""
        lock = self._path / "rows" / _COMPACT_LOCK
        for _ in range(2):
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return lock
            except FileExistsError:
                try:  # a compactor that crashed leaves its lock behind
                    if time.time() - lock.stat().st_mtime < STALE_TMP_SECONDS:
                        return None
                    lock.unlink()
                except OSError:
                    return None
        return None

    def _finish_compactions(self) -> None:
        """Delete files that merged files replace, then their lists."""
        rows = self._path / "rows"
        for side in rows.glob(f"*.parquet{_REPLACES}"):
            merged = rows / side.name[: -len(_REPLACES)]
            if merged.exists():
                for name in _read_json(side):
                    try:
                        (rows / name).unlink(missing_ok=True)
                    except OSError:  # still open by a reader (Windows)
                        pass
                if any((rows / name).exists() for name in _read_json(side)):
                    continue
            side.unlink(missing_ok=True)

    def compact(self) -> int:
        """Merge the study's rows files into as few files as possible.

        Each flush writes a file, so ``flush_every=1`` makes one file per
        row, and reading many small files is slow. Compacting is safe while
        other threads and processes read and write: readers never see a row
        twice or miss one, and files written meanwhile are left for next
        time. If another process is compacting, this returns at once.
        Files whose column types can't be combined stay separate.

        Returns:
            The number of files merged (0 if there was nothing to do).
        """
        self.flush()
        lock = self._compact_lock()
        if lock is None:
            return 0
        try:
            self._finish_compactions()
            files = self._listed_files()
            tables = [_read_parquet(f, None) for f in files]
            merged = 0
            for group in _groups(tables):
                if len(group) < 2:
                    continue
                old = [files[i] for i in group]
                leaves = [leaf for i in group for leaf in _leaves(tables[i], files[i])]
                table = _concat_tables(
                    [tables[i].replace_schema_metadata(None) for i in group]
                )
                name = _new_name(old[0].name.split("-")[0] + "c")
                side = self._path / "rows" / f"{name}{_REPLACES}"
                _write_json(side, [f.name for f in old])
                self._write_rows(table, leaves, name)
                merged += len(old)
            self._finish_compactions()
            return merged
        finally:
            lock.unlink(missing_ok=True)

    # ------------------------------------------------------------ reading

    def to_dataframe(self) -> pd.DataFrame:
        """Every row of the study as one ``DataFrame``.

        Rows come in the order they were written. Rows this ``Study`` holds
        in its buffer are included; rows other writers have not flushed yet
        are not. Columns: ``run_id``, ``row``, the bank's columns, the
        outputs, then ``status``, ``error`` and ``wall_time``.
        """
        df = self._read()
        if df is None:
            return pd.DataFrame(columns=[*LEAD, *self._param_columns, *TAIL])
        front = [*LEAD, *(c for c in self._param_columns if c in df.columns)]
        back = [c for c in TAIL if c in df.columns]
        middle = [c for c in df.columns if c not in front and c not in back]
        df = df.reindex(columns=front + middle + back)
        df["row"] = df["row"].astype("Int64")
        return df

    def _read(self, columns: list[str] | None = None) -> pd.DataFrame | None:
        """Rows on disk and in the buffer, or None when there are none."""
        for attempt in range(_READ_RETRIES):
            with self._lock:  # one snapshot of files and buffer
                files = self._listed_files()
                buffered = list(self._buffer)
            try:
                tables = [_read_parquet(f, columns) for f in files]
                break
            except OSError:  # a compaction removed a file: list again
                if attempt == _READ_RETRIES - 1:
                    raise
                time.sleep(0.05)
        for table in buffered:
            if columns is not None:
                table = table.select([c for c in columns if c in table.column_names])
            tables.append(table)
        tables = [t.replace_schema_metadata(None) for t in tables]
        frames = _tables_to_frames(tables)
        return _concat(frames) if frames else None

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
            params: A ``ParameterSet`` or a row from ``iterrows()``, a list
                of them, a ``DataFrame`` (with vector parameters as arrays,
                or flat ``g[0]``, ``g[1]``... columns as a study stores
                them) or an array of sampled values.
            include_failed: Count failed evaluations as done, so they are
                not tried again. By default only ``"ok"`` rows count.
            rtol: Relative tolerance of each value.

        Returns:
            A boolean array with one entry per set: ``design[~study.done(design)]``
            is what is left to run.
        """
        names = self._bank.dim_names
        if isinstance(params, pd.DataFrame) and set(names) <= set(params.columns):
            query = params[names].to_numpy(dtype=float)  # a study's own layout
        else:
            params = self._normalize(params)
            query = np.atleast_2d(self._bank.to_array(params)).astype(float)
        df = self._read(["status", *names])
        if df is None:
            return np.zeros(len(query), dtype=bool)
        keep = df["status"].isin(STATUSES if include_failed else ["ok"])
        stored = df.loc[keep].reindex(columns=names).to_numpy(dtype=float)
        return _match(query, stored, rtol)

    # ------------------------------------------------------------ merging

    @classmethod
    def merge(
        cls,
        *studies: Study | str | Path,
        into: str | Path,
        allow_bank_change: bool = False,
    ) -> Study:
        """Combine studies, such as those of two machines, into one folder.

        Rows and run records are copied. Each flushed batch is copied once,
        even if ``into`` already has it (from an earlier merge) or a study
        was compacted since, so merging again adds only new rows. ``into``
        may be one of the studies. Buffered rows of ``Study`` objects passed
        in are flushed first.

        Args:
            studies: Studies or their folders.
            into: The folder to merge into; created if needed.
            allow_bank_change: Merge studies whose banks differ. The result
                takes the bank of the last one.

        Returns:
            The merged study. It has your bank if you passed a ``Study``
            that has it; otherwise the saved one (see ``bank`` in
            :class:`Study` about Python callables).

        Raises:
            ValueError: The banks differ and ``allow_bank_change`` is False.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # read-only is fine here
            sources = [s if isinstance(s, Study) else Study(s) for s in studies]
        if not sources:
            raise ValueError("Give at least one study to merge.")
        target = Path(into)
        meta_path = target / "study.json"
        banks = [_normal(bank_dict(s.bank)) for s in sources]
        lost: dict[str, None] = {}
        if meta_path.exists():
            meta = _read_json(meta_path)
            banks.append(meta["bank"])
            lost.update(dict.fromkeys(meta.get("callables_left_out") or []))
        if not allow_bank_change and any(b != banks[0] for b in banks):
            raise ValueError(
                "The studies have different banks; pass allow_bank_change=True "
                "to merge them anyway."
            )
        for src in sources:
            lost.update(
                dict.fromkeys(
                    _read_json(src.path / "study.json").get("callables_left_out") or []
                )
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for src in sources:
                src.flush()
                Study(target, src.bank, allow_bank_change=allow_bank_change)
        # The sources' banks may have been loaded without their callables:
        # keep the record of what was left out.
        meta = _read_json(meta_path)
        meta["callables_left_out"] = list(lost)
        _write_json(meta_path, meta)

        _, pq = _arrow()
        writer = cls.__new__(cls)
        writer._path = target
        have = {leaf[0] for f in writer._listed_files() for leaf in _file_leaves(f)}
        for src in sources:
            if src.path.resolve() == target.resolve():
                continue
            for f in src._read_listed():
                leaves = _file_leaves(f)
                new = [leaf for leaf in leaves if leaf[0] not in have]
                if not new:
                    continue
                table = _read_parquet(f, None)
                if len(new) < len(leaves):  # keep only the batches not there yet
                    parts, start = [], 0
                    for name, n in leaves:
                        if name not in have:
                            parts.append(table.slice(start, n))
                        start += n
                    table = _concat_tables(parts)
                writer._write_rows(table.replace_schema_metadata(None), new)
                have.update(leaf[0] for leaf in new)
            for f in (src.path / "runs").glob("*.json"):
                dest = target / "runs" / f.name
                if not dest.exists():
                    _write_atomic(dest, lambda p, f=f: p.write_bytes(f.read_bytes()))
        mine = [
            s
            for s in sources
            if not s._read_only and _normal(bank_dict(s.bank)) == meta["bank"]
        ]
        if mine:
            return cls(target, mine[-1].bank)
        with warnings.catch_warnings():
            if lost:
                warnings.simplefilter("ignore", UserWarning)
            return cls(target)

    def _read_listed(self) -> list[Path]:
        with self._lock:
            return self._listed_files()


def _flat_names(name: str, columns: Any) -> Iterator[str]:
    """``name[0]``, ``name[1]``, ... as far as they are in ``columns``."""
    i = 0
    while f"{name}[{i}]" in columns:
        yield f"{name}[{i}]"
        i += 1


def _to_table(frame: pd.DataFrame) -> Any:
    pa, _ = _arrow()
    return pa.Table.from_pandas(frame, preserve_index=False).replace_schema_metadata(
        None
    )


def _to_tables(batch: pd.DataFrame, outputs: Any) -> list[Any]:
    """Arrow tables of a batch: one, or one per row if types differ by row.

    Raises ValueError naming an output Arrow cannot store at all.
    """
    errors = _arrow_errors()
    try:
        return [_to_table(batch)]
    except errors as e:
        first = e
    try:  # an output's type differs between rows (a number, then text)
        return [_to_table(batch.iloc[[i]]) for i in range(len(batch))]
    except errors:
        pass
    for col in outputs:
        for i in range(len(batch)):
            try:
                _to_table(batch[[col]].iloc[[i]])
            except errors as e:
                raise ValueError(
                    f"Output {col!r} cannot be stored in a Parquet file: {e}. "
                    "Use numbers, strings, bools, arrays, or lists and dicts "
                    "of them. Nothing was added."
                ) from e
    raise ValueError(f"These rows cannot be stored: {first}") from first


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate frames whose columns may differ, without dtype warnings."""
    if len(frames) == 1:
        return frames[0]
    columns: dict[str, None] = {}
    for f in frames:
        columns.update(dict.fromkeys(f.columns))
    # All-missing columns are put back by the reindex below.
    frames = [f.dropna(axis=1, how="all") for f in frames]
    out = pd.concat(frames, ignore_index=True)
    return out.reindex(columns=list(columns))
