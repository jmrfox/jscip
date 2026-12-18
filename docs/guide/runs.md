# Recording runs and results

A fit or a sensitivity analysis can run a model thousands of times. A **study** keeps every parameter set you evaluate, with its outputs and a record of exactly what produced it: the seed, the commit of your code, the package versions and the bank. You can stop at any time, resume where you left off, combine the results of several machines, and load everything back as one `DataFrame`.

A study is a folder. It needs the `store` extra, which installs pyarrow:

```bash
pip install "jscip[store] @ git+https://github.com/jmrfox/jscip.git"
```

## Save results

The model here is the passive cell of `examples/neuron_models.py`: the voltage response to a current step. It returns a voltage trace and its steady-state value.

```python
import numpy as np
from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    ParameterBank,
)
from jscip.runs import RunRecord, Study

bank = ParameterBank(
    {
        "R_in": IndependentScalarParameter(  # input resistance (ohm)
            1e8, is_sampled=True, range=(5e7, 5e8), scale="log"
        ),
        "tau_m": IndependentScalarParameter(  # membrane time constant (s)
            0.02, is_sampled=True, range=(0.005, 0.05), scale="log"
        ),
        "V_rest": IndependentScalarParameter(-0.070),  # (V)
        "I_step": IndependentScalarParameter(5e-11),  # (A)
        "C_m": DerivedScalarParameter("tau_m / R_in"),  # capacitance (F)
    }
)

t = np.linspace(0, 0.1, 51)  # 0 to 100 ms


def step_response(t, R_in, tau_m, V_rest, I_step):
    """Voltage of a passive cell; the current step starts at t = 0."""
    return V_rest + I_step * R_in * (1 - np.exp(-np.maximum(t, 0.0) / tau_m))


def simulate(ps):
    v = step_response(t, ps["R_in"], ps["tau_m"], ps["V_rest"], ps["I_step"])
    return {"v": v, "v_ss": v[-1]}


design = bank.sample(8, seed=0)
record = RunRecord.capture(seed=0, bank=bank, tags={"cell": "CA1 pyramidal"})

with Study("fit-ca1", bank) as study:
    for _, ps in design.iterrows():
        study.add(ps, simulate(ps), record=record)

df = study.to_dataframe()
print(df[["R_in", "tau_m", "C_m", "v_ss", "status"]].head(3))
```

```text title="Output"
           R_in     tau_m           C_m      v_ss status
0  2.167363e+08  0.017482  8.066094e-11 -0.059199     ok
1  9.305864e+07  0.043057  4.626853e-10 -0.065803     ok
2  5.494694e+07  0.032721  5.954976e-10 -0.067382     ok
```

Each row holds the parameter set (fixed and derived values too), the outputs, and some bookkeeping:

| Column | What it holds |
| --- | --- |
| `run_id` | The run that produced the row; see [Run records](#run-records) |
| `row` | The row's index in its run |
| every bank parameter | Vector parameters get one column per element, `g[0]`, `g[1]`, ... as in `bank.dim_names` |
| every output | Numbers are columns; arrays such as `v` are list columns: each cell holds a NumPy array |
| `status` | `"ok"` or `"failed"` |
| `error` | The error text of a failed run |
| `wall_time` | Seconds the evaluation took, if you pass `wall_time=` |

`add` takes one parameter set (as here) or many at once: a `DataFrame` such as `bank.sample(n)` returns, or a list of `ParameterSet` objects, with a list of output dicts. Columns you leave out of a `DataFrame` (fixed and derived parameters) are filled in by the bank.

Rows are written to disk in batches: every `flush_every` rows (100 by default), a minute after the oldest unwritten row, and when the `with` block ends, even through an exception. When each evaluation takes long, use `Study(path, bank, flush_every=1)` so a crash loses nothing.

## Record failures

A simulation that fails is a result too: it tells you where the model breaks. Record it with `status="failed"` and the error, and the run carries on.

```python
import time


def simulate_checked(ps):
    if ps["tau_m"] < 0.006:
        raise RuntimeError("time step too large for tau_m")
    return simulate(ps)


with Study("fit-ca1-checked", bank) as study:
    for _, ps in design.iterrows():
        start = time.perf_counter()
        try:
            outputs, status, error = simulate_checked(ps), "ok", None
        except RuntimeError as e:
            outputs, status, error = None, "failed", str(e)
        study.add(
            ps,
            outputs,
            status=status,
            error=error,
            wall_time=time.perf_counter() - start,
        )

df = study.to_dataframe()
print(df["status"].value_counts().to_dict())
print(df.loc[df["status"] == "failed", "error"].iloc[0])
```

```text title="Output"
{'ok': 6, 'failed': 2}
time step too large for tau_m
```

## Resume after a crash

`study.done(design)` says which parameter sets the study already has, so a run that stopped can carry on where it was. Write the loop once and run it again after a crash: it skips what is done.

```python
design = bank.sample(20, seed=1)


def run(stop_after=None):
    with Study("fit-ca1-resume", bank, flush_every=1) as study:
        todo = design[~study.done(design)]
        print(f"{len(todo)} of {len(design)} sets to run")
        for i, (_, ps) in enumerate(todo.iterrows()):
            if i == stop_after:
                raise KeyboardInterrupt  # the machine went down here
            study.add(ps, simulate(ps))


try:
    run(stop_after=12)
except KeyboardInterrupt:
    pass
run()
print(len(Study("fit-ca1-resume").to_dataframe()), "rows")
```

```text title="Output"
20 of 20 sets to run
8 of 20 sets to run
20 rows
```

Sets are matched on their sampled values, each within a relative tolerance (`rtol=1e-9`), so values that went through a file still match, and tiny SI values such as 1e-12 S are told apart. Failed sets are run again; pass `include_failed=True` to skip them too.

## Run records

A `RunRecord` says how a run was produced. `RunRecord.capture()` records:

- a new `run_id`, the `seed` and the start time (UTC);
- the host, Python version and operating system;
- the versions of jscip, NumPy, SciPy and pandas, and of any package you name with `packages=["optuna", "neuron"]`;
- the git commit of your code and whether it had uncommitted changes (`git_dirty`). It looks at the current folder, or at `repo=`; outside a git repository both are None;
- the bank, as `bank.to_dict()` gives it;
- your `tags`.

A study stores each record once, in `runs/<run_id>.json`. If you don't pass one to `add`, the study captures one the first time and uses it for all its rows.

```python
(record,) = Study("fit-ca1").runs()
print(record.seed, record.tags)
print(sorted(record.packages)[:4])
```

```text title="Output"
0 {'cell': 'CA1 pyramidal'}
['jscip', 'numpy', 'pandas', 'scipy']
```

Save a record on its own with `record.to_json(path)`, and load it with `RunRecord.from_json(path)`.

## Several workers

Threads can share one `Study`. Processes each write their own files, so any number of them can add to the same folder at once. Give each worker its own study: open `Study(path)` inside the worker, or send it one (a `Study` pickles; the copy starts with an empty buffer and keeps adding to the same run).

```python
from concurrent.futures import ThreadPoolExecutor

design = bank.sample(16, seed=2)

with Study("fit-ca1-parallel", bank) as study:

    def evaluate(i):
        ps = design.iloc[i]
        study.add(ps, simulate(ps), row=i)  # row: the set's place in the design

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(evaluate, range(len(design))))

df = study.to_dataframe().sort_values("row")
print(len(df), df["run_id"].nunique())
```

```text title="Output"
16 1
```

Pass `row=` when you know each set's place in the design, as here; otherwise rows are counted per writer.

## Merge studies from two machines

Copy the study folders to one place and merge them. Both must have the same bank.

```python
with Study("laptop", bank) as a:
    for _, ps in bank.sample(5, seed=10).iterrows():
        a.add(ps, simulate(ps))
with Study("cluster", bank) as b:
    for _, ps in bank.sample(30, seed=11).iterrows():
        b.add(ps, simulate(ps))

merged = Study.merge("laptop", "cluster", into="fit-ca1-all")
print(len(merged.to_dataframe()), "rows from", len(merged.runs()), "runs")
```

```text title="Output"
35 rows from 2 runs
```

Merging copies files and never copies one twice, so merging again after more runs adds only the new rows.

## Load and plot

`to_dataframe()` gives everything as one `DataFrame`, ready for pandas. Here, the parameter sets whose steady state is closest to a target of -60 mV:

```python
df = Study("fit-ca1-all").to_dataframe()
df["error_mV"] = 1e3 * (df["v_ss"] - -0.060).abs()
best = df.nsmallest(3, "error_mV")
print(best[["R_in", "tau_m", "error_mV"]].round(4))
```

```text title="Output"
            R_in   tau_m  error_mV
7   1.997415e+08  0.0061    0.0129
30  1.952384e+08  0.0194    0.2938
14  2.093407e+08  0.0082    0.4670
```

Each cell of the `v` column is a voltage trace, so plotting the best fits takes a few lines:

<!-- docs-test: skip (needs matplotlib) -->
```python
import matplotlib.pyplot as plt

for _, row in best.iterrows():
    plt.plot(1e3 * t, 1e3 * row["v"], label=f"R_in = {row['R_in']:.2g} ohm")
plt.xlabel("time (ms)")
plt.ylabel("voltage (mV)")
plt.legend()
plt.show()
```

## The folder

```text
fit-ca1/
    study.json              the bank, the jscip version, when it was created
    runs/<run_id>.json      one run record per run
    rows/<name>.parquet     one file per batch of rows
```

The rows are ordinary Parquet files: other tools, such as `pandas.read_parquet` or DuckDB, can read them. Never edit files in place; add rows through a study.

Opening a study with a different bank raises an error, so the results of two models are not mixed by mistake. If you changed the bank on purpose, for example widened a range, pass `allow_bank_change=True`: the study switches to the new bank and keeps the old one in `study.json`. `Study(path)` without a bank opens a study with the bank it saved. Python callables (functions used as constraints or derived parameters) cannot be saved, so a bank loaded this way lacks them; pass your bank to keep them.
