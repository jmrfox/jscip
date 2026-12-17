# Jordan's Scientific Parameters: `jscip` 

A lightweight Python framework for managing parameters in scientific workflows. Define scalar and vector parameters with ranges, constraints, and dependencies, then sample configurations for simulations, optimization, or uncertainty quantification.

("_jay-skip"_)

[Documentation](https://jmrfox.github.io/jscip/)

## Features

- **Independent parameters**: floats, ints and bools; scalars and vectors; fixed or sampled.
- **Priors**: uniform/log-uniform over a range, or any distribution (normal, lognormal, gamma, Poisson, any `scipy.stats` one), truncated to the range.
- **Derived parameters and constraints**: Python callables or safe expression strings such as `"g_Na / g_K"`.
- **Fast, reproducible sampling**: `seed=`/`rng=`, vectorized batches, batch rejection for constraints.
- **Prior density**: `log_prob` for Bayesian inference and SBI.
- **Optimizer-ready**: bounds, a log-aware unit-cube map, and Sobol/LHS/Halton/grid designs.
- **Config files**: save and load a bank as a dict, JSON or YAML.
- **Several representations**: `ParameterSet`, pandas `DataFrame`, flat NumPy arrays.

## Installation

### From source

```bash
git clone https://github.com/jmrfox/jscip.git
cd jscip
pip install .
```

Or using `uv`:

```bash
git clone https://github.com/jmrfox/jscip.git
cd jscip
uv pip install .
```

YAML support is an optional extra: `pip install ".[yaml]"`.

[Optuna](https://jmrfox.github.io/jscip/adapters/optuna/) studies over a bank: `pip install ".[optuna]"`.

[pymoo](https://jmrfox.github.io/jscip/adapters/pymoo/) multi-objective optimization over a bank: `pip install ".[pymoo]"`.

[CMA-ES](https://jmrfox.github.io/jscip/adapters/cma/) fits of a bank's parameters: `pip install ".[cma]"`.

[SALib](https://jmrfox.github.io/jscip/adapters/salib/) sensitivity analysis over a bank: `pip install ".[salib]"`.

Genetic algorithms over a bank: [BluePyOpt](https://jmrfox.github.io/jscip/adapters/bluepyopt/) with `pip install ".[bluepyopt]"`, or [DEAP](https://jmrfox.github.io/jscip/adapters/deap/) with `pip install ".[deap]"`.

Simulation-based inference over a bank with [sbi](https://jmrfox.github.io/jscip/adapters/sbi/): `pip install ".[sbi]"`.

### For development (editable install)

```bash
git clone https://github.com/jmrfox/jscip.git
cd jscip
pip install -e .
# or: uv pip install -e .
```

## Quick Start

```python
from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank

bank = ParameterBank(
    {
        # Conductances span decades: sample them log-uniformly.
        "g_Na": IndependentScalarParameter(0.12, is_sampled=True, range=(0.01, 1.0), scale="log"),
        "g_K": IndependentScalarParameter(0.036, is_sampled=True, range=(0.001, 0.1), scale="log"),
        # Any prior, truncated to the range and renormalized.
        "E_L": IndependentScalarParameter(
            -54.3, is_sampled=True, range=(-75.0, -45.0),
            distribution={"kind": "normal", "loc": -60.0, "scale": 5.0},
        ),
        "T_ms": IndependentScalarParameter(500.0),           # fixed
        "ratio": DerivedScalarParameter("g_Na / g_K"),       # derived (safe expression)
    },
    constraints=["ratio > 3"],                               # or any callable
)

ps = bank.sample(seed=0)            # one ParameterSet
df = bank.sample(1000, seed=0)      # pandas DataFrame, constraints satisfied
lp = bank.log_prob(df)              # log prior of each row
u = bank.to_unit(bank.to_array(df)) # [0, 1]^dim for optimizers
design = bank.design(64, method="sobol", seed=1)
bank.to_json("params.json")         # and ParameterBank.from_json("params.json")
```

Fixed values only? `IndependentParameter(value)` is a shorthand:

```python
from jscip import IndependentParameter, ParameterBank

bank = ParameterBank({"T_ms": IndependentParameter(500.0), "seed": IndependentParameter(0)})
bank.get_value("T_ms")      # 500.0
bank["T_ms"].value = 100    # stored as 100.0 (the type follows the first value)
```

## Concepts

### Parameters

| Class | What it holds |
| --- | --- |
| `IndependentScalarParameter(value, is_sampled=False, range=None, distribution=None, scale=None, ...)` | One int, float or bool, fixed or sampled. |
| `IndependentVectorParameter(value, is_sampled=False, range=None, distribution="uniform", cov=None, mean=None, scale="linear")` | A 1D array; element-wise uniform or a multivariate normal truncated to `range`. |
| `DerivedScalarParameter(function_or_expression)` | A value computed from other parameters. May use other derived parameters, in any order. |
| `DerivedVectorParameter(function, output_shape)` | An array computed from other parameters. |

`IndependentParameter(value, ...)` and `DerivedParameter(function, ...)` build the scalar or vector class from their arguments.

### Priors

A sampled scalar parameter needs a `range` or a `distribution`:

- **No distribution**: uniform over `range`; log-uniform when `scale="log"`; uniform over the integers `low..high` for int parameters; a fair coin for bool parameters.
- **A distribution**: a config dict, `{"kind": ..., ...}`, or a frozen `scipy.stats` distribution. Kinds: `uniform`, `loguniform`, `normal`, `lognormal`, `expon`, `gamma`, `beta` (float), `poisson`, `binomial`, `randint` (int), `bernoulli` (bool), and `scipy` (`{"kind": "scipy", "name": "t", "args": [3]}`). A distribution whose values don't fit the parameter type is rejected. A sampled parameter with a `loguniform` prior gets `scale="log"` automatically.
- **Both**: the distribution is truncated to the range and renormalized. Sampling uses the inverse CDF, so truncation is exact.

`bank.log_prob(x)` adds up each sampled parameter's log density (or log mass), under that truncated, renormalized prior. It is `-inf` outside a parameter's support and for any set that breaks a constraint. Constraints do not renormalize the prior. Fixed parameters add nothing. It accepts a `ParameterSet`, a list of them, a `DataFrame`, or an array of shape `(dim,)` or `(n, dim)`, and is vectorized.

`bank.lower_bounds` / `bank.upper_bounds` are each dimension's range, or the distribution's support when there is no range, so they can be `±inf`.

### The array convention

Wherever a bank reads or returns a plain NumPy array, the array holds the **sampled parameters only**, in the bank's order, with vector parameters flattened. Its width is `bank.dim`, and `bank.dim_names` names the columns (`"v[0]"`, `"v[1]"`, ...). Fixed parameters take their `value` and derived parameters are recomputed. `array_mode=True` makes `sample()` and `design()` return such arrays instead of `ParameterSet`/`DataFrame`. It does not change what an array contains.

```python
bank.to_array(df)                  # (n, dim)
bank.array_to_instance(x[0])       # full ParameterSet
bank.array_to_dataframe(x)         # full DataFrame
```

### Sampling, seeds and constraints

`sample(size, seed=..., rng=...)` draws every parameter `n` times at once with a `numpy.random.Generator`: pass a `seed` for reproducible draws, or an `rng` to share one generator. With constraints, whole batches are drawn and filtered until `n` pass. The budget is `max_attempts × n` candidate draws (default 100 × n). If the budget runs out, `ConstraintSamplingError` (a `RuntimeError`) reports the acceptance rate.

A constraint can be:

- a callable `f(ps) -> bool`, called once per row;
- `Constraint(f, vectorized=True)` (or `bank.add_constraint(f, vectorized=True)`), where `f` receives the whole batch as a `DataFrame` and returns a boolean array. This is much faster;
- an expression string such as `"g_Na > 2 * g_K"`, which is vectorized and can be saved.

### Expressions

Derived parameters and constraints can be written as strings: `"g_Na / g_K"`, `"log10(tau) < 2 and a <= b"`. They are parsed with `ast` and run by a small interpreter that allows only arithmetic, comparisons, `and`/`or`/`not`, `x if c else y`, and a fixed list of functions (`log`, `exp`, `sqrt`, `abs`, `min`, `max`, ...). `sum`, `mean` and `norm` reduce a vector parameter row by row. Parameter names take precedence over the constants `pi` and `e`. Bool values count as 0/1 in arithmetic. Attribute access, indexing and any other call are rejected, and nothing goes through `eval`.

### Unit cube

`bank.to_unit(x)` maps sampled values into `[0, 1]^dim`. The map is linear between each dimension's bounds, and linear in `log10` for `scale="log"` parameters. `bank.from_unit(u)` maps back and rounds int and bool dimensions. Both work on 1D and 2D arrays. Every sampled dimension needs finite bounds, so give a range to parameters with unbounded priors.

### Designs

`bank.design(n, method="sobol" | "lhs" | "halton" | "grid", seed=...)` builds a space-filling design with `scipy.stats.qmc`. Each coordinate is mapped through its parameter's inverse CDF, so the points follow the prior. For `"grid"`, `n` is the number of points per dimension; parameters with their own `grid_points` use those. Points that break a constraint are dropped unless `drop_infeasible=False`. A design returns the same types as `sample(n)`. `compute_hypergrid()` still returns the product of the `grid_points` as a list of `ParameterSet` objects.

### Saving and loading

```python
bank.to_dict(); ParameterBank.from_dict(d)
bank.to_json("bank.json"); ParameterBank.from_json("bank.json")
bank.to_yaml("bank.yaml"); ParameterBank.from_yaml("bank.yaml")   # pip install "jscip[yaml]"
```

Parameters, distributions, expression-string derived parameters and constraints, `texnames` and settings are saved. Python callables can't be saved. `to_dict()` raises for them; `to_dict(callables="skip")` leaves them out and logs their names, so you can re-attach them with `add_parameter` / `add_constraint` after loading. Loading never runs `eval`. Even so, a config file can describe an enormous grid, so check files that come from someone else before you load them.

### TeX names

```python
bank = ParameterBank(params, texnames={"g_Na": r"$\bar g_{Na}$"})
bank.sampled_texnames
```

## Examples

See the [`examples/`](examples/) directory for complete workflows:

- `basics.py`: defining parameters and sampling
- `priors_and_designs.py`: priors, log scale, seeds, `log_prob`, unit cube, designs and JSON
- `constraints.py`: working with constraints
- `derived.py`: computing derived quantities
- `vector_parameters.py`: vector parameters
- `hypergrid.py`: grids
- `merge.py`: merging banks
- `integration.py`: flat arrays for optimizers
- `sbi_passive_membrane.py`: simulation-based inference with `sbi` (needs `jscip[sbi]`)

## API Reference

Full API documentation is available at [https://jmrfox.github.io/jscip/](https://jmrfox.github.io/jscip/)

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md), and [CHANGELOG.md](CHANGELOG.md) for what changed in each release.

## License

This package is distributed under the MIT License.
