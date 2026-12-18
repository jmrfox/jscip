# jscip

jscip manages the parameters of a scientific model. You describe each parameter once: its value, range, prior and constraints. jscip then draws samples, computes prior densities, and hands the same description to the optimizer you want to use. It is built mostly for fitting biophysical neuron models, where conductances span decades and many combinations make no sense.

```python
from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    ParameterBank,
)

bank = ParameterBank(
    {
        # Conductances span decades, so search them on a log scale (S/cm2).
        "g_Na": IndependentScalarParameter(
            0.12, is_sampled=True, range=(0.01, 1.0), scale="log"
        ),
        "g_K": IndependentScalarParameter(
            0.036, is_sampled=True, range=(0.001, 0.1), scale="log"
        ),
        # A normal prior, cut off at the range (mV).
        "E_L": IndependentScalarParameter(
            -54.3,
            is_sampled=True,
            range=(-75.0, -45.0),
            distribution={"kind": "normal", "loc": -60.0, "scale": 5.0},
        ),
        "C_m": IndependentScalarParameter(1.0),  # fixed
        "ratio": DerivedScalarParameter("g_Na / g_K"),  # computed
    },
    constraints=["ratio > 3"],
)

df = bank.sample(1000, seed=0)  # 1000 valid cells, as a DataFrame
log_prior = bank.log_prob(df)  # for Bayesian inference
design = bank.design(64, method="sobol", seed=1)  # evenly spread points
unit = bank.to_unit(bank.to_array(df))  # [0, 1] coordinates for optimizers
bank.to_json("cell.json")  # keep the bank with your results

print(df.head(3).round(3))
```

```text title="Output"
    g_Na    g_K     E_L  C_m    ratio
0  0.188  0.001 -50.114  1.0  176.973
1  0.423  0.016 -67.058  1.0   26.482
2  0.669  0.050 -58.416  1.0   13.349
```

## Where to go next

- **[Getting started](getting-started.md)**: install jscip and fit a cell in five minutes.
- **[Tutorial](tutorial.md)**: take a spiking neuron from recording to sensitivity analysis to a fit.
- **[Adapters](adapters/index.md)**: pick an optimizer or analysis tool and connect it to your bank.
- **[User guide](guide/parameters.md)**: one page per concept.
- **[Examples](examples.md)**: short scripts with their output.
- **[API reference](api/index.md)**: every class and function.

Coming from 0.1? Read [what changed](migrating.md). The name is pronounced "jay-skip" and stands for Jordan's Scientific Parameters.
