# BluePyOpt

[BluePyOpt](https://github.com/BlueBrain/BluePyOpt) fits neuron models with multi-objective genetic algorithms. `BankEvaluator` lets its optimisers search a jscip bank.

```bash
pip install "jscip[bluepyopt] @ git+https://github.com/jmrfox/jscip.git"
```

NEURON is not required.

## Fit a bank

Write a function that takes a `ParameterSet` and returns one score per objective. Lower is better.

```python
import numpy as np
from bluepyopt.deapext.optimisations import IBEADEAPOptimisation

from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    ParameterBank,
)
from jscip.adapters.bluepyopt import (
    BankEvaluator,
    hof_to_dataframe,
    individual_to_instance,
)

# A passive cell, in SI units.
bank = ParameterBank(
    {
        "g_leak": IndependentScalarParameter(
            5e-9, is_sampled=True, range=(1e-10, 1e-6), scale="log"
        ),
        "g_h": IndependentScalarParameter(
            1e-9, is_sampled=True, range=(1e-12, 1e-7), scale="log"
        ),
        "C_m": IndependentScalarParameter(
            1e-10, is_sampled=True, range=(1e-12, 1e-9), scale="log"
        ),
        "g_tot": DerivedScalarParameter("g_leak + g_h"),
    },
    constraints=["g_h < g_leak"],
)


def scores(ps):
    r_in = 1 / ps["g_tot"]
    tau = ps["C_m"] / ps["g_tot"]
    return [
        abs(r_in - 1e8) / 1e7,
        abs(tau - 0.020) / 0.002,
    ]  # in standard deviations


evaluator = BankEvaluator(bank, scores, ["R_in", "tau_m"])
opt = IBEADEAPOptimisation(evaluator=evaluator, offspring_size=40, seed=1)
population, hof, log, history = opt.run(max_ngen=40)

best = individual_to_instance(bank, hof[0])  # a ParameterSet
df = hof_to_dataframe(
    bank, hof, objective_names=["R_in", "tau_m"]
)  # parameters and scores
```

`scores` can also return a dict keyed by objective name, or a plain number when there is one objective.

## What the optimiser sees

| `space=` | Individual | Use it when |
| --- | --- | --- |
| `"unit"` (default) | Positions in `[0, 1]`; log-scale parameters are linear in `log10` | Almost always |
| `"raw"` | The values, with the bank's bounds | You need individuals in physical units |

In raw space most steps land in the top decade of a conductance's range. DEAP's crossover also treats two values closer than `1e-14` as equal, which blocks it for picofarad capacitances and similar SI values. If you use `space="raw"`, pass it to `individual_to_instance` and `hof_to_dataframe` too.

## Constraints and failed simulations

An individual that breaks a bank constraint gets `penalty` (default `1e9`) for every objective, and your function is not called. A single score that is `NaN` or infinite is replaced by the penalty. If a real score reaches the penalty you get a `RuntimeWarning`: raise `penalty=`.

BluePyOpt starts from a uniform population, which may be largely infeasible. To start from the prior, with every constraint satisfied, pass your own:

```python
start = bank.to_unit(bank.to_array(bank.sample(40, seed=0))).tolist()
opt.run(max_ngen=40, parent_population=start)
```

## Use a BluePyOpt cell model

If you already have a `bluepyopt.ephys` `CellEvaluator` (cell model, protocols, eFEL objectives, simulator), call it from the objective function. This part needs NEURON.

<!-- docs-test: skip (needs NEURON and a cell model) -->
```python
# cell_evaluator = bluepyopt.ephys.evaluators.CellEvaluator(
#     cell_model=cell, param_names=["gnabar_hh", "gkbar_hh"],
#     fitness_protocols=protocols, fitness_calculator=calculator, sim=nrn)

bank = ParameterBank(
    {
        # S/cm2, the unit of NEURON's hh mechanism.
        "gnabar_hh": IndependentScalarParameter(
            0.12, is_sampled=True, range=(1e-2, 1.0), scale="log"
        ),
        "gkbar_hh": IndependentScalarParameter(
            0.036, is_sampled=True, range=(1e-3, 0.1), scale="log"
        ),
    },
    constraints=["gnabar_hh > gkbar_hh"],
)


def simulate(ps):
    cell_evaluator.sim.initialize()
    return cell_evaluator.evaluate_with_dicts(
        {name: float(ps[name]) for name in cell_evaluator.param_names}
    )


names = [objective.name for objective in cell_evaluator.objectives]
evaluator = BankEvaluator(bank, simulate, names)
```

- Every name in the cell evaluator's `param_names` must be a parameter in the bank. It can be fixed or derived there, so a tied conductance can be an expression.
- Leave `bounds` off the ephys parameters, or make them at least as wide as the bank's. BluePyOpt raises an error for a value outside them.

## Run in parallel

Pass a parallel map, for example `map_function=pool.map` from a `multiprocessing.Pool`. The evaluator is then pickled, so write constraints and derived parameters as expression strings or module-level functions, not lambdas.

## Reference

::: jscip.adapters.bluepyopt
