# Getting started

Install jscip, then fit a passive cell to a voltage trace. The fit uses SciPy, which comes with jscip, so you need nothing else.

## Install

jscip needs Python 3.12 or later. It is not on PyPI, so install it from GitHub (this needs [git](https://git-scm.com)):

```bash
pip install "jscip @ git+https://github.com/jmrfox/jscip.git"
```

With [uv](https://docs.astral.sh/uv/), put `uv` in front: `uv pip install ...`.

### Optional extras

Each adapter needs one more package. Name the extra in square brackets to install it too:

```bash
pip install "jscip[optuna] @ git+https://github.com/jmrfox/jscip.git"
```

| Extra | What it adds |
| --- | --- |
| `optuna` | [Bayesian optimization](adapters/optuna.md) (TPE) and other samplers |
| `salib` | [Sensitivity analysis](adapters/salib.md): which parameters matter |
| `bluepyopt` | [Genetic algorithms for neuron models](adapters/bluepyopt.md); includes DEAP |
| `deap` | [Your own genetic algorithm](adapters/deap.md) |
| `pymoo` | [Multi-objective optimization](adapters/pymoo.md) (NSGA-II) |
| `cma` | [CMA-ES](adapters/cma.md) fits |
| `sbi` | [Simulation-based inference](adapters/sbi.md); install PyTorch first |
| `yaml` | [Saving banks as YAML](guide/saving.md) |

For several at once, separate them with commas: `jscip[optuna,salib]`.

This installs the latest code on GitHub, which includes the adapters. The `v0.2.0` release does not have them, although both report version 0.2.0. To keep your project on one version, pin a commit: `...jscip.git@<commit>`, using the newest one in the [commit list](https://github.com/jmrfox/jscip/commits/main).

## Fit a cell in five minutes

A cell at rest received a small hyperpolarizing current step of -50 pA, and its voltage was recorded for 100 ms. We want the leak conductance, capacitance and resting potential that reproduce the recording. The model is a passive membrane: a resistor and a capacitor in parallel. Run these blocks in order, in a script or a notebook.

### 1. Describe the parameters

A `ParameterBank` holds every parameter of the model by name. This page uses SI units (siemens, farads, volts, seconds), but jscip doesn't mind which units you use, as long as your model agrees.

```python
import numpy as np
from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    ParameterBank,
)

bank = ParameterBank(
    {
        # The first number is the default value. Sampled parameters are the ones to fit.
        "g_L": IndependentScalarParameter(
            1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"
        ),
        "C_m": IndependentScalarParameter(
            1e-10, is_sampled=True, range=(1e-11, 1e-9), scale="log"
        ),
        "E_L": IndependentScalarParameter(
            -0.065, is_sampled=True, range=(-0.080, -0.050)
        ),
        # Without is_sampled=True a parameter is fixed.
        "I_step": IndependentScalarParameter(-5e-11),
        # Derived parameters are computed from the others.
        "tau_m": DerivedScalarParameter("C_m / g_L"),
    },
    constraints=["tau_m < 0.1"],  # skip cells slower than 100 ms
)
```

`scale="log"` spreads the search evenly over decades. Use it for anything whose range covers a factor of ten or more.

`print(bank.sampled)` shows the parameters to fit, in order: `['g_L', 'C_m', 'E_L']`. That order matters whenever you pass plain lists or arrays.

### 2. Draw some cells

```python
print(bank.sample(3, seed=0).to_string(float_format="{:.3g}".format))
```

```text title="Output"
       g_L      C_m     E_L  I_step    tau_m
0 1.88e-08 1.08e-11 -0.0618  -5e-11 0.000574
1 7.42e-08 1.21e-10 -0.0685  -5e-11  0.00163
2 4.28e-08 3.98e-11 -0.0501  -5e-11 0.000928
```

Each row is one complete cell that satisfies the constraint. The `seed` makes the draws repeatable.

### 3. Write the model

The model takes one parameter set and returns a voltage trace. A parameter set (`ParameterSet`) is a pandas Series with every parameter in it, derived ones included, so `ps["tau_m"]` is already computed. This cell has a formula; with your own model, run your simulator here.

```python
t = np.linspace(0, 0.1, 101)


def simulate(ps):
    return ps["E_L"] + ps["I_step"] / ps["g_L"] * (
        1 - np.exp(-t / ps["tau_m"])
    )
```

We have no real recording, so make one from known values plus 0.2 mV of noise. A good fit should find those values again.

```python
truth = bank.array_to_instance([5e-9, 1.5e-10, -0.070])  # g_L, C_m, E_L
recording = simulate(truth) + np.random.default_rng(0).normal(0, 2e-4, t.size)
```

`array_to_instance` turns a plain list of the sampled values, in the order of `bank.sampled`, into a full parameter set.

### 4. Fit

Optimizers work best when every parameter runs from 0 to 1. `bank.from_unit` turns such a point into parameter values, using the log scale where you asked for it.

```python
from scipy.optimize import differential_evolution


def to_cell(u):
    return bank.array_to_instance(bank.from_unit(u))


def loss(u):
    ps = to_cell(u)
    if not bank.is_feasible(ps):  # breaks a constraint
        return 1000.0  # any number worse than a real fit
    return 1000 * np.sqrt(
        np.mean((simulate(ps) - recording) ** 2)
    )  # RMS error, mV


result = differential_evolution(
    loss, bounds=[(0, 1)] * bank.dim, rng=0, maxiter=40
)
best = to_cell(result.x)

print(f"RMS error: {result.fun:.2f} mV")
for name in ["g_L", "C_m", "E_L", "tau_m"]:
    print(f"{name}: fitted {best[name]:.3g}, true {truth[name]:.3g}")
```

```text title="Output"
RMS error: 0.19 mV
g_L: fitted 5.03e-09, true 5e-09
C_m: fitted 1.52e-10, true 1.5e-10
E_L: fitted -0.0701, true -0.07
tau_m: fitted 0.0303, true 0.03
```

The error is down to the noise we added, and the fitted values are within a few percent of the true ones.

### 5. Keep the result

Store the fitted values as the bank's defaults and save it:

```python
for name in bank.sampled:
    bank[name].value = best[name]
bank.to_json("fitted_cell.json")

again = ParameterBank.from_json("fitted_cell.json")
print(f"{again.get_default_values()['tau_m']:.3f} s")
```

```text title="Output"
0.030 s
```

## Use your own model

Keep the steps above and change two things:

- **The bank**: your parameters, with ranges wide enough to hold the answer.
- **`simulate`**: set your model's parameters from `ps`, run it, and return what you recorded.

If a simulation takes seconds or more, use an optimizer that needs fewer runs, such as [Optuna](adapters/optuna.md). The [adapters overview](adapters/index.md) helps you choose, and the [tutorial](tutorial.md) shows a full fit of a spiking neuron.
