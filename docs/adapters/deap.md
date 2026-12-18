# DEAP

[DEAP](https://deap.readthedocs.io) is a toolkit for writing evolutionary algorithms. `register_bank` fills a DEAP toolbox with everything that depends on the search space, so you can run `eaMuPlusLambda` and similar algorithms on a jscip bank.

```bash
pip install "jscip[deap] @ git+https://github.com/jmrfox/jscip.git"
```

```python
import random

from deap import algorithms, base, tools

from jscip import IndependentScalarParameter, ParameterBank
from jscip.adapters.deap import (
    hof_to_dataframe,
    individual_to_instance,
    register_bank,
)

# A passive cell, in SI units.
bank = ParameterBank(
    {
        "g_leak": IndependentScalarParameter(
            5e-9, is_sampled=True, range=(1e-10, 1e-6), scale="log"
        ),
        "C_m": IndependentScalarParameter(
            1e-10, is_sampled=True, range=(1e-12, 1e-9), scale="log"
        ),
    },
    constraints=["C_m / g_leak < 0.1"],  # time constant below 100 ms
)

toolbox = base.Toolbox()
register_bank(toolbox, bank)


def evaluate(ind):
    ps = individual_to_instance(bank, ind)
    if not bank.is_feasible(ps):
        return (1e9,)
    r_in, tau = 1 / ps["g_leak"], ps["C_m"] / ps["g_leak"]
    return (abs(r_in - 1e8) / 1e7 + abs(tau - 0.020) / 0.002,)


toolbox.register("evaluate", evaluate)
toolbox.register("select", tools.selTournament, tournsize=3)

random.seed(0)
hof = tools.HallOfFame(10)
algorithms.eaMuPlusLambda(
    toolbox.population(n=64, design="sobol"),
    toolbox,
    mu=64,
    lambda_=64,
    cxpb=0.6,
    mutpb=0.4,
    ngen=40,
    halloffame=hof,
    verbose=False,
)
print(hof_to_dataframe(bank, hof))
```

## What gets registered

| Name | What it does |
| --- | --- |
| `attributes()` | One list of genes drawn from the prior, subject to the constraints |
| `individual()` | An individual made from `attributes()` |
| `population(n, design=None)` | `n` individuals from the prior, or from a `"sobol"`, `"lhs"` or `"halton"` design |
| `mate` | `cxSimulatedBinaryBounded` within the bank's bounds |
| `mutate` | `mutPolynomialBounded` within the bank's bounds |

You register `evaluate` and `select`. Register any of the others again to replace it.

- **Constraints** hold for the starting population only. Crossover and mutation can break them, so check `bank.is_feasible` in `evaluate`, as above.
- **Designs** drop points that break a constraint. `population` fills the gap with prior draws, so you always get `n`.
- **Seeds**: everything follows `random.seed`, as in DEAP.
- **Several objectives**: pass one weight each, such as `weights=(-1.0, -1.0)`, or your own class with `individual=creator.Individual`.
- **Space**: individuals are positions in `[0, 1]` by default. [The BluePyOpt page](bluepyopt.md#what-the-optimiser-sees) explains `space="raw"`.

## Reference

::: jscip.adapters.deap
