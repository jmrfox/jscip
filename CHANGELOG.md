# Changelog

## Unreleased

### Added

- **Run records and results studies** (`jscip.runs`; `Study` needs the new
  `store` extra, which installs pyarrow). `RunRecord.capture()` records what
  produced a run: seed, start time, host, Python and package versions, the
  git commit and dirty flag of your code, the bank and free-form tags; it
  saves to JSON. `Study(path, bank)` is a folder that keeps every evaluated
  parameter set with its outputs (numbers as columns, arrays such as voltage
  traces as list columns), `status`, `error`, wall time and run id, in
  Parquet files that parallel threads and processes write without sharing.
  `study.done(design)` resumes a run after a crash, `to_dataframe()` loads
  everything, `runs()` lists the records and `Study.merge` combines studies
  from several machines. Opening a study with a different bank raises
  unless `allow_bank_change=True`; opening one whose bank had Python
  callables without passing the bank warns and is read-only. `row` holds
  the set's index in its run's design when `add(row=...)` is given. New
  guide page: "Recording runs and results".

## 0.3.0 (2026-12-17)

The adapters release: Optuna, pymoo, CMA-ES, SALib, BluePyOpt, DEAP and sbi
work on a `ParameterBank`, with new documentation. Install it from GitHub
with `pip install "jscip @ git+https://github.com/jmrfox/jscip.git@v0.3.0"`.

### Deprecated

- **`jscip.adapters.optuna.suggest` is now `params_from_trial`.** It
  returns a trial's `ParameterSet`: on a running trial it asks Optuna for
  the values, and on a finished one (`study.best_trial`) it reads them back.
  The old name still works and emits a `DeprecationWarning`.

### Changed

- **A log-uniform prior now implies `scale="log"`.** This covers
  `{"kind": "loguniform"}` and scipy's `loguniform`/`reciprocal` without a
  `loc`, on a sampled scalar parameter. Before, `scale` stayed `"linear"`, so
  `to_unit`/`from_unit`, `log_scale_mask` and default grid spacing treated
  the parameter as linear, and optimizers barely searched its small values.
  Samples, Sobol/LHS/Halton designs and `log_prob` do not change. An explicit
  `scale="linear"` with such a prior is an error, and the default `value`
  must be positive. Files saved by 0.2.0 still load, with the log scale. For
  a linear grid, pass `grid_scale="linear"`.

### Added

- **New documentation**: getting started, a tutorial, a user guide, an
  adapters overview, an examples gallery and a migration page. CI runs every
  code block and example in it.
- **Optuna adapter** (`jscip.adapters.optuna`, the `optuna` extra):
  `params_from_trial`, `make_objective`, `constraints_func`, `enqueue_design` and
  `study_to_dataframe` run Optuna studies over a bank, with constraints,
  multi-objective studies and starting points drawn from the prior.
- **pymoo adapter** (`jscip.adapters.pymoo`, the `pymoo` extra):
  runs multi-objective optimizers such as NSGA-II on a bank. `BankProblem`
  maps the bank's bounds, log scales and constraints to a pymoo problem,
  `initial_population` starts it from a space-filling design,
  `IntegerRepair` rounds int and bool parameters, and `result_to_dataframe`
  returns the Pareto set.
- `ParameterBank.constraint_violations(x)`: how far each parameter set is
  from satisfying each constraint. Expression strings give real amounts
  (`"a < b"` gives `a - b`); Python callables give 1 or 0.
- **BluePyOpt adapter** (the `bluepyopt` extra):
  `jscip.adapters.bluepyopt.BankEvaluator` turns a bank and an objective
  function into a BluePyOpt evaluator.
- **DEAP adapter** (the `deap` extra):
  `jscip.adapters.deap.register_bank` registers a bank's individuals,
  population and bounded operators on a DEAP toolbox.
  `individual_to_instance` and `hof_to_dataframe` read the results of both.

- **CMA-ES adapter** (`jscip.adapters.cma`, the `cma` extra):
  `minimize` fits a bank's sampled parameters with pycma, `BankCMA` is an
  ask/tell loop for simulations run in parallel batches, and `cma_options`
  sets up your own pycma code. Log scales, int and bool parameters, constraints
  and failed (NaN) simulations are handled.
- **SALib adapter** (`jscip.adapters.salib`, the `salib` extra) for
  global sensitivity analysis. `sample` builds Sobol, Morris, FAST and Latin
  hypercube designs over a bank's priors, and `analyze` returns the indices
  as a `DataFrame` after checking that the samples still match their design.

- **`sbi` adapter** (`jscip.adapters.sbi`, the `sbi` extra).
  `to_sbi_prior` turns a bank into a `torch` distribution for
  simulation-based inference, in the parameters' own values or in unit-cube
  coordinates. `make_simulator` wraps a simulator that takes a `ParameterSet`
  or a `DataFrame`, and `samples_to_dataframe` converts posterior samples
  back to full parameter sets.

### Fixed

- **Install commands in error messages work.** jscip is not on PyPI, so
  the hint for a missing extra is now
  `pip install "jscip[<extra>] @ git+https://github.com/jmrfox/jscip.git"`
  rather than `pip install jscip[<extra>]`, which failed.
- **Printing a `ParameterSet` shows tiny values.** pandas printed values
  such as a 1e-9 S conductance as `0.0`; each value now prints with six
  significant digits (`1e-09`), vectors included.
- `to_array`, and `sample`/`design` in `array_mode`, return an empty
  `(0, dim)` array for zero rows, for example when the constraints reject
  every point of a design. They used to raise `ValueError`.
- `from_unit` no longer emits overflow warnings for linear parameters with
  values above about 308.

## 0.2.0 (2026-12-17)

The foundations release: real priors, reproducible and fast sampling, unit-cube
maps, space-filling designs and config files. These give optimizer and
inference adapters (SBI, pymoo, BluePyOpt, Optuna, CMA-ES, SALib) one shared
core to build on.

### Breaking changes

- **One array convention.** Every plain NumPy array a bank reads or returns
  (`array_to_instance`, `log_prob`, `instance_to_array`, `to_unit`, `sample`
  and `design` in `array_mode`) holds the **sampled parameters only**, in
  canonical order, with vectors flattened. Its width is `bank.dim`. Before,
  with `array_mode=False`, `array_to_instance` and `log_prob` expected one
  slot per parameter, derived parameters included, and ignored the slots of
  fixed and derived ones. `array_mode` now only picks the return type of
  `sample` and `design`.
- **`log_prob` returns the log prior density.** It used to return `0.0`
  inside the ranges and `-inf` outside. It now adds up each sampled
  parameter's `logpdf`/`logpmf`, truncated to its range and renormalized, so
  a uniform parameter on `(0, 2)` contributes `-log 2`. It is still `-inf`
  outside a range and for any set that breaks a constraint.
- **Sampling uses `numpy.random.Generator`.** Use `seed=` or `rng=` on
  `sample`, `design` and `Parameter.sample`. `np.random.seed()` no longer
  affects jscip.
- **Int parameters sample every integer in `range` with equal
  probability.** Before, the value was drawn from a float uniform and
  truncated, so `high` was almost never drawn.
- **`mvnormal` vector parameters are truncated to `range`, not clipped.**
  Draws outside the range are redrawn, instead of piling up on the bounds.
  The mean defaults to the middle of the range; pass `mean=` to change it.
- **Constrained sampling raises `ConstraintSamplingError`** (a subclass of
  `RuntimeError`, so existing `except RuntimeError` still works) when more
  than `max_attempts × n` candidate draws are needed. The error reports the
  acceptance rate.
- **Strings are accepted as constraints and derived parameters.** They are
  parsed as safe expressions, so a string that used to be rejected as "not
  callable" may now be a valid constraint.
- **Bank-built `ParameterSet`s have `object` dtype**, so int and bool values
  stay int and bool. `instances_to_dataframe` and `sample(n)` keep int and
  bool columns, where before they were cast to float.
- **Distributions must fit the parameter type.** Bernoulli needs a bool
  parameter, Poisson/binomial/randint need an int parameter, and continuous
  distributions need a float parameter.
- `ParameterBank.sampled_indices` is now a read-only property, so it is
  always current.
- A sampled parameter whose range has `low == high` is rejected (use
  `is_sampled=False` for a fixed value). 0.1 accepted it for scalars.
- `log_prob` of a non-integer value for an int or bool parameter is `-inf`;
  before, the value was rounded first.
- `grid_scale` now defaults to the parameter's `scale` rather than
  `"linear"`. The result only differs for parameters with `scale="log"`,
  which is new.
- **Assigning a fractional number to an int parameter raises
  `ValueError`.** `p.value = 150.7` on a parameter declared with `100` used
  to store 150.7 (0.1) and is now refused instead of being cut to 150. Whole
  floats such as `150.0` are accepted and stored as `150`. Declare the
  parameter with a float (`100.0`) to store fractions. The same applies to
  changing `param_type` to `"int"` when the value is fractional. Constructors
  still truncate, as in 0.1: `IndependentScalarParameter(1.7,
  param_type="int")` stores 1.
- **Bool parameters read from float arrays round at 0.5** (`0.1` is `False`),
  matching `from_unit`. Any nonzero float used to be `True`.
- **Distribution configs reject unknown keys** (for example `"std"` for
  `normal`, which needs `"scale"`), and priors with invalid parameters
  (a scale `<= 0`) or infinite bounds for `uniform`/`loguniform`/`randint`
  are rejected when the parameter is built.
- **Expressions check how many arguments each function gets**
  (`log(x, base)` is an error rather than writing into `base`). In a
  derived parameter or constraint, a parameter named `e` or `pi` always
  means the parameter, also when it is computed later.
- `to_dict(callables="skip")` skips only derived parameters and
  constraints; an independent parameter that cannot be saved raises.
- The bank lives in `jscip.bank`. `jscip.parameter_bank` still re-exports
  it, and every `from jscip import ...` name still works.

### Fixed

- A derived parameter can use other derived parameters, declared in any
  order. Cycles raise a clear `ValueError`.
- `log_prob` checks constraints once per set, even when no parameter is
  sampled. It no longer crashes for a sampled parameter with a
  distribution and no range.
- `lower_bounds`/`upper_bounds` use the distribution's support (possibly
  `±inf`) for a sampled parameter without a range.
- `add_parameter` accepts `DerivedVectorParameter`.
- `instances_to_dataframe` keeps int and bool dtypes.
- `compute_hypergrid` gives sampled parameters without `grid_points` their
  `value`, instead of leaving `NaN`.
- Int parameters and discrete priors with a non-integer range (say
  `(0.5, 3.5)`) only draw the integers inside it (1 to 3).

### Added

- `ParameterBank.is_feasible(x)` and `evaluate_constraints(x)` (one column
  per constraint), and the `log_scale_mask` and `integer_mask` properties
  (one entry per sampled dimension), for optimizers and adapters.
- YAML configs read `1e-3` as a float (YAML 1.2 style), not a string.
- `round(x, 2)` in expressions; `max(v)`/`min(v)` of one vector reduce it.

- `distribution=` on `IndependentScalarParameter`: a config dict (`uniform`,
  `loguniform`, `normal`, `lognormal`, `expon`, `gamma`, `beta`,
  `bernoulli`, `poisson`, `binomial`, `randint`, or any `scipy.stats`
  distribution via `{"kind": "scipy", "name": ..., "args": [...]}`), or a
  frozen `scipy.stats` distribution. It is truncated to `range` when both
  are given.
- `scale="log"` (log10) on scalar and uniform vector parameters. It gives a
  log-uniform default prior, log-spaced grids and a log-aware unit-cube map.
- `IndependentParameter(value, ...)` and `DerivedParameter(function, ...)`
  shorthands, which build the scalar or vector class.
- Vectorized batch sampling (n draws per parameter at once) with batch
  rejection for constraints.
- `Constraint(f, vectorized=True)` and `add_constraint(f, vectorized=True)`:
  `f` receives the whole batch as a `DataFrame`. `DerivedScalarParameter`
  takes `vectorized=True` too.
- Safe expression strings for derived parameters and constraints
  (`jscip.Expression`): parsed with `ast`, never passed to `eval`.
- `bank.to_unit(x)` / `bank.from_unit(u)`, on 1D and 2D arrays.
- `bank.design(n, method="sobol" | "lhs" | "halton" | "grid", seed=...)`,
  mapped through each parameter's prior with `scipy.stats.qmc`.
- `bank.to_dict()` / `from_dict`, `to_json` / `from_json`, `to_yaml` /
  `from_yaml`. YAML needs the optional extra `jscip[yaml]`.
- `bank.dim`, `bank.dim_names`, `bank.to_array()`, `bank.array_to_dataframe()`,
  `bank.independent_names`, `bank.derived_names`, `bank.max_attempts`.
  Parameters gain `log_prob`, `ppf`, `bounds`, `prior` and `to_config`.
- CI lints, format-checks and runs `examples/`, and tests with the yaml
  extra.

### Migrating `toric_spines_sim`

`toric_spines_sim` builds `ParameterBank({name: IndependentParameter(value),
...})` with fixed values only. It reads values back with `get_value`,
`bank[name].value`, `bank.parameters` and `get_default_values()`.
Its bank builds unchanged: `IndependentParameter(value)` now returns an
`IndependentScalarParameter`, and all 33 parameters keep their int and float
types (checked by running its `make_simulator_parameter_bank()` against
0.2.0). **One behaviour changes:** a parameter's type follows its first
value, so `rL_ohm_cm: IndependentParameter(100)` is an int parameter.
Setting it to `150.7` stored 150.7 at the commit it locks (`4167167`); it
now raises `ValueError` (whole numbers such as `150` still work). The scripts
we found only set whole numbers, but a fitted resistivity would fail, so
declare it as `IndependentParameter(100.0)`. Do the same for any other
parameter that is written as an int but may take fractional values.

To update it:

1. Pin the release instead of the moving `main` branch, for example
   `jscip = { git = "https://github.com/jmrfox/jscip.git", tag = "v0.2.0" }`
   in `[tool.uv.sources]`, then run `uv lock --upgrade-package jscip`. Its
   lock currently points at commit `4167167`, which predates both the
   module split and this release.
2. Notebook calls such as `IndependentParameter(5.0, is_sampled=True,
   range=(1.0, 10.0))` keep working. `pb.sample()` now takes `seed=` for
   reproducible draws.
3. Change `rL_ohm_cm: IndependentParameter(100)` to
   `IndependentParameter(100.0)` (see above).
4. Optional: move the bank's values into a JSON or YAML file with
   `pb.to_json("params.json")` and `ParameterBank.from_json(...)`.

## 0.1.0

First release.
