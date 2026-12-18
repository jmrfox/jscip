# Tutorial: fit a spiking neuron

You have recorded a neuron: its voltage during a small current step, and its firing rate at five larger currents. This tutorial finds the parameters of a model that reproduces both. You will:

1. describe the parameters in a bank;
2. write the model and compare it with the recording;
3. find out which parameters matter, and fix one that doesn't;
4. fit the rest with Optuna, polish the result, and try a genetic algorithm;
5. check the fit and save it.

The model is a leaky integrate-and-fire neuron: a passive membrane that fires and resets when it reaches a threshold. It has a formula, so everything runs in under a minute and you don't need NEURON. The steps are the same for a slower simulator.

Install jscip with the three extras used here. [Getting started](getting-started.md) explains the basics.

```bash
pip install "jscip[salib,optuna,bluepyopt] @ git+https://github.com/jmrfox/jscip.git"
```

Run the blocks in order, in one script or notebook.

## 1. Describe the parameters

All values are in SI units.

```python
import numpy as np
from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    ParameterBank,
)

bank = ParameterBank(
    {
        # Leak conductance (S) and capacitance (F) span decades: log scale.
        "g_L": IndependentScalarParameter(
            1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"
        ),
        "C_m": IndependentScalarParameter(
            1e-10, is_sampled=True, range=(2e-11, 1e-9), scale="log"
        ),
        # Resting potential (V): most cells sit near -70 mV, so use a normal prior.
        "E_L": IndependentScalarParameter(
            -0.070,
            is_sampled=True,
            range=(-0.085, -0.055),
            distribution={"kind": "normal", "loc": -0.070, "scale": 0.005},
        ),
        "V_th": IndependentScalarParameter(
            -0.050, is_sampled=True, range=(-0.055, -0.035)
        ),  # threshold (V)
        "t_ref": IndependentScalarParameter(
            0.002, is_sampled=True, range=(0.001, 0.005)
        ),  # refractory period (s)
        "tau_m": DerivedScalarParameter("C_m / g_L"),  # time constant (s)
        "I_rheo": DerivedScalarParameter(
            "g_L * (V_th - E_L)"
        ),  # smallest current that fires (A)
    },
    constraints=[
        "tau_m > 0.002 and tau_m < 0.1",
        "V_th - E_L > 0.005",
    ],
)
```

The constraints rule out cells that would waste simulation time: membranes that are far too fast or slow, and thresholds right next to rest.

This page uses SI units. jscip works with any units, such as NEURON's mV, ms and S/cm2, as long as your model uses the same ones.

When no `distribution` is given, the prior is uniform over the range, or log-uniform with `scale="log"`. A distribution is cut off at the range. Optimizers search the whole range; the priors decide where sampling, designs and sensitivity analysis put their points. [Parameters and priors](guide/parameters.md) has the details.

## 2. Write the model

Two functions, one per recording. Each takes a parameter set `p`.

```python
t = np.linspace(0, 0.1, 101)  # s
step_current = -5e-11  # A, for the voltage trace
currents = np.array([1, 2, 3, 4, 5]) * 1e-10  # A, for the firing rates


def voltage(p):
    return p["E_L"] + step_current / p["g_L"] * (1 - np.exp(-t / p["tau_m"]))


def firing_rate(p, current):
    v_inf = p["E_L"] + current / p["g_L"]  # where the voltage would settle
    with np.errstate(invalid="ignore", divide="ignore"):
        interval = p["t_ref"] + p["tau_m"] * np.log(
            (v_inf - p["E_L"]) / (v_inf - p["V_th"])
        )
        return np.where(
            v_inf > p["V_th"], 1 / interval, 0.0
        )  # silent below threshold
```

We make the recording from known values, so that we can judge the fit at the end. With real data, load your own arrays instead. Plain lists of values follow the order of `bank.sampled`:

```python
print(bank.sampled)
```

```text title="Output"
['g_L', 'C_m', 'E_L', 'V_th', 't_ref']
```

```python
truth = bank.array_to_instance(
    [1.2e-8, 2.4e-10, -0.068, -0.049, 0.002]
)  # g_L, C_m, E_L, V_th, t_ref
rng = np.random.default_rng(1)
recorded_voltage = voltage(truth) + rng.normal(
    0, 2e-4, t.size
)  # 0.2 mV of noise
recorded_rate = firing_rate(truth, currents) + rng.normal(
    0, 1.0, 5
)  # 1 Hz of noise
print("recorded rates (Hz):", recorded_rate.round(1))
```

```text title="Output"
recorded rates (Hz): [ 0.9 -0.1 33.4 54.2 70.9]
```

Now score a parameter set against the recording. Dividing each error by its noise puts millivolts and hertz on one scale: a score near 1 means "as close as the noise allows".

```python
def errors(p):
    v = np.mean(((voltage(p) - recorded_voltage) / 2e-4) ** 2)
    r = np.mean(((firing_rate(p, currents) - recorded_rate) / 1.0) ** 2)
    return [float(v), float(r)]


print("default cell:", np.round(errors(bank.get_default_values()), 1))
print("true cell:   ", np.round(errors(truth), 1))
```

```text title="Output"
default cell: [ 249.4 2021.1]
true cell:    [0.7 0.6]
```

## 3. Find the parameters that matter

Fewer parameters make a faster fit. A Sobol sensitivity analysis says how much of the change in an output comes from each parameter. Here, the output is the firing rate at 200 pA.

```python
from jscip.adapters import salib

design = salib.sample(bank, "sobol", 1024, seed=0, constraints="ignore")
rates = firing_rate(design, 2e-10)  # all rows at once
print(len(design), "model runs")
print(salib.analyze(bank, "sobol", rates, design).round(2))
```

```text title="Output"
7168 model runs
             S1  S1_conf    ST  ST_conf
parameter                              
g_L        0.29     0.06  0.61     0.11
C_m        0.16     0.07  0.50     0.08
E_L        0.01     0.03  0.15     0.06
V_th       0.04     0.03  0.12     0.03
t_ref     -0.00     0.02  0.05     0.02
```

The model handles a whole `DataFrame` at once. A simulator that takes one cell at a time needs a loop: `rates = [simulate(p) for p in design.to_dict("records")]`. A Sobol design costs `n * (parameters + 2)` runs, here 1024 × 7. For a slow model, screen with the cheaper Morris method first; the [SALib page](adapters/salib.md#methods) compares the methods.

`S1` is the share of the variance a parameter explains by itself. `ST` adds its interactions with the others. The `_conf` columns are the 95% margins of error. The analysis needs every point of its design, so `constraints="ignore"` keeps the cells that break a constraint. That is fine here because the model still returns a sensible rate for them.

`g_L` and `C_m` dominate. `t_ref` has the smallest `ST`, so we fix it at a typical 2 ms and fit the other four. There is no fixed threshold: `t_ref` would matter more at high firing rates, where the refractory period takes up more of each interval. Analyse each output you fit, and keep a parameter if it matters for any of them.

To fix it, replace it in a copy of the bank with a parameter that is not sampled:

```python
fit_bank = bank.copy()
fit_bank.parameters["t_ref"] = IndependentScalarParameter(0.002)
print(fit_bank.sampled)
```

```text title="Output"
['g_L', 'C_m', 'E_L', 'V_th']
```

!!! note "Small is not zero"
    Fixing a parameter moves its error into the others. If your score stays well above 1, free it again by fitting `bank` itself, which still samples it.

## 4. Fit

### With Optuna

Optuna's default method, TPE, learns from each run where to look next. It suits models that take seconds or minutes per run. `make_objective` gives your function a full `ParameterSet`. Cells that break a constraint are not simulated: Optuna records them as pruned trials, which still count towards `n_trials`. `enqueue_design` starts the search from points spread over the priors.

```python
import optuna
from jscip.adapters.optuna import enqueue_design, make_objective, params_from_trial

optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
enqueue_design(study, fit_bank, 32, seed=0)
study.optimize(
    make_objective(fit_bank, lambda p: sum(errors(p))), n_trials=300
)

best = params_from_trial(fit_bank, study.best_trial)  # reads the best trial back
print("errors:", np.round(errors(best), 2))
```

```text title="Example output"
errors: [1.27 1.06]
```

Your numbers may differ a little with another version of Optuna.

### Polish the result

Optuna finds the right region, but closes in on the minimum slowly. Finish with a local optimizer that starts from Optuna's best cell. SciPy's Nelder-Mead works on the unit cube, where every parameter runs from 0 to 1:

```python
from scipy.optimize import minimize


def loss(u):
    p = fit_bank.array_to_instance(fit_bank.from_unit(u))
    return sum(errors(p)) if fit_bank.is_feasible(p) else 1e6


result = minimize(
    loss,
    fit_bank.to_unit(best),
    method="Nelder-Mead",
    bounds=[(0, 1)] * fit_bank.dim,
)
best = fit_bank.array_to_instance(fit_bank.from_unit(result.x))
print(result.nfev, "more runs; errors:", np.round(errors(best), 2))
```

```text title="Example output"
241 more runs; errors: [0.72 0.23]
```

Both errors are now at the level of the noise.

### With a genetic algorithm

The bank and the model stay the same when you change the optimizer. BluePyOpt evolves a population and keeps the two errors apart, so you don't have to decide how to add them up. It needs more runs, but they can run in parallel.

```python
from bluepyopt.deapext.optimisations import IBEADEAPOptimisation
from jscip.adapters.bluepyopt import BankEvaluator, hof_to_dataframe

evaluator = BankEvaluator(fit_bank, errors, ["voltage", "rate"])
optimisation = IBEADEAPOptimisation(
    evaluator=evaluator, offspring_size=50, seed=1
)
population, hall_of_fame, log, history = optimisation.run(max_ngen=40)

cells = hof_to_dataframe(
    fit_bank, hall_of_fame, objective_names=["voltage", "rate"]
)
print(
    cells[["g_L", "C_m", "E_L", "V_th", "voltage", "rate"]]
    .head(3)
    .to_string(float_format="{:.3g}".format)
)
```

```text title="Example output"
       g_L      C_m     E_L    V_th  voltage  rate
0 1.16e-08 2.04e-10 -0.0679 -0.0469     1.18  1.32
1 1.12e-08 2.06e-10 -0.0675 -0.0464     1.64 0.925
2  1.2e-08 2.06e-10 -0.0679 -0.0474    0.872  1.71
```

Its best cells also have errors near 1, with a capacitance about 15% below the true one: the recording does not pin `C_m` down tightly, and different methods land in different places within that slack. The rest of this page goes on with the polished Optuna cell, `best`. For parallel runs, see the [BluePyOpt page](adapters/bluepyopt.md#run-in-parallel). The [adapters overview](adapters/index.md) lists the other tools, including [CMA-ES](adapters/cma.md) and [pymoo](adapters/pymoo.md), and when to use each.

## 5. Check the fit

Compare the polished cell with the recording and, since we know them, with the true values.

```python
print("recorded (Hz):", recorded_rate.round(0))
print("fitted (Hz):  ", firing_rate(best, currents).round(0))
for name in ["g_L", "C_m", "E_L", "V_th", "tau_m", "I_rheo"]:
    print(f"{name:7} fitted {best[name]:9.3g}   true {truth[name]:9.3g}")
```

```text title="Example output"
recorded (Hz): [ 1. -0. 33. 54. 71.]
fitted (Hz):   [ 0.  0. 34. 54. 71.]
g_L     fitted  1.18e-08   true   1.2e-08
C_m     fitted   2.4e-10   true   2.4e-10
E_L     fitted    -0.068   true    -0.068
V_th    fitted   -0.0491   true    -0.049
tau_m   fitted    0.0203   true      0.02
I_rheo  fitted  2.24e-10   true  2.28e-10
```

Look at the values as well as the score. Before polishing, the errors were already close to 1, yet the capacitance was about 30% too high. Refit with another seed too: if different values fit equally well, the recording does not pin them down.

## 6. Save it

Store the fitted values as the defaults of the bank. The file keeps the ranges, priors, constraints and formulas with them. In a later session, `ParameterBank.from_json(...).get_default_values()` gives the fitted cell, ready to simulate.

```python
for name in fit_bank.sampled:
    fit_bank[name].value = best[name]
fit_bank.to_json("fitted_neuron.json")

loaded = ParameterBank.from_json("fitted_neuron.json")
print(loaded.get_default_values().equals(fit_bank.get_default_values()))
```

```text title="Output"
True
```

## Use your own model

Replace `voltage` and `firing_rate` with calls to your simulator:

- **Inputs**: set your model from `p["g_L"]` and the rest. With NEURON, assign them to the section and mechanism variables, in the units the bank uses.
- **Outputs**: run, and return arrays that line up with your recording, such as the voltage at the recorded times.
- **Errors**: divide each by an estimate of its noise, such as the standard deviation across repeated sweeps, so that different features add up fairly.
- **Failures**: if a run can crash or never spike, return a large error, or `NaN` where the optimizer accepts it. The [CMA-ES](adapters/cma.md) and [BluePyOpt](adapters/bluepyopt.md#constraints-and-failed-simulations) pages say how each handles it.
- **Budget**: with seconds per run, use fewer, smarter runs: Morris before Sobol, and Optuna or CMA-ES before a genetic algorithm.
