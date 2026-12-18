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

## Install

Python 3.12 or later. jscip is not on PyPI, so install it from GitHub:

```bash
pip install "jscip @ git+https://github.com/jmrfox/jscip.git"
```

Adapters for optimizers and analysis tools are optional extras, for example `pip install "jscip[optuna,salib] @ git+https://github.com/jmrfox/jscip.git"`. The extras are `optuna`, `salib`, `bluepyopt`, `deap`, `pymoo`, `cma`, `sbi` and `yaml`.

## Example

```python
from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    ParameterBank,
)

bank = ParameterBank(
    {
        # Conductances span decades: sample them log-uniformly.
        "g_Na": IndependentScalarParameter(
            0.12, is_sampled=True, range=(0.01, 1.0), scale="log"
        ),
        "g_K": IndependentScalarParameter(
            0.036, is_sampled=True, range=(0.001, 0.1), scale="log"
        ),
        # Any prior, truncated to the range and renormalized.
        "E_L": IndependentScalarParameter(
            -54.3,
            is_sampled=True,
            range=(-75.0, -45.0),
            distribution={"kind": "normal", "loc": -60.0, "scale": 5.0},
        ),
        "T_ms": IndependentScalarParameter(500.0),  # fixed
        "ratio": DerivedScalarParameter(
            "g_Na / g_K"
        ),  # derived (safe expression)
    },
    constraints=["ratio > 3"],  # or any callable
)

ps = bank.sample(seed=0)  # one ParameterSet
df = bank.sample(1000, seed=0)  # pandas DataFrame, constraints satisfied
lp = bank.log_prob(df)  # log prior of each row
u = bank.to_unit(bank.to_array(df))  # [0, 1]^dim for optimizers
design = bank.design(64, method="sobol", seed=1)
bank.to_json("params.json")  # and ParameterBank.from_json("params.json")
```

## Documentation

- [Getting started](https://jmrfox.github.io/jscip/getting-started/): install jscip and fit a cell in five minutes
- [Tutorial](https://jmrfox.github.io/jscip/tutorial/): sensitivity analysis and a fit of a spiking neuron
- [User guide](https://jmrfox.github.io/jscip/guide/parameters/): one page per concept
- [Adapters](https://jmrfox.github.io/jscip/adapters/): which optimizer or analysis tool to use, and how
- [Examples](https://jmrfox.github.io/jscip/examples/): the scripts in [`examples/`](examples/) with their output
- [API reference](https://jmrfox.github.io/jscip/api/)
- [Migrating from 0.1](https://jmrfox.github.io/jscip/migrating/) and the [changelog](CHANGELOG.md)

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

This package is distributed under the MIT License.
