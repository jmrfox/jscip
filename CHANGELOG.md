# Changelog

## 0.2.0 (unreleased)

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
**Its code needs no change**: `IndependentParameter(value)` now returns an
`IndependentScalarParameter`, and every call above behaves as before. This
was checked by running its `make_simulator_parameter_bank()` against 0.2.0.

To update it:

1. Pin the release instead of the moving `main` branch, for example
   `jscip = { git = "https://github.com/jmrfox/jscip.git", tag = "v0.2.0" }`
   in `[tool.uv.sources]`, then run `uv lock --upgrade-package jscip`. Its
   lock currently points at commit `4167167`, which predates both the
   module split and this release.
2. Notebook calls such as `IndependentParameter(5.0, is_sampled=True,
   range=(1.0, 10.0))` keep working. `pb.sample()` now takes `seed=` for
   reproducible draws.
3. Optional: move the bank's values into a JSON or YAML file with
   `pb.to_json("params.json")` and `ParameterBank.from_json(...)`.

## 0.1.0

First release.
