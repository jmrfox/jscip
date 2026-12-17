# CMA-ES

CMA-ES is a good first choice for fitting 3 to 100 continuous parameters when
the objective has no gradient, as with most neuron simulations.
`jscip.adapters.cma` runs [pycma](https://github.com/CMA-ES/pycma) over a
bank's sampled parameters.

```bash
pip install "jscip[cma]"
```

## Fit a cell

```python
import numpy as np
from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank
from jscip.adapters.cma import minimize

bank = ParameterBank(
    {
        # SI units; conductance and capacitance span decades, so use a log scale.
        "g_leak": IndependentScalarParameter(1e-7, is_sampled=True, range=(1e-10, 1e-6), scale="log"),
        "C_m": IndependentScalarParameter(1e-11, is_sampled=True, range=(1e-12, 1e-9), scale="log"),
        "E_L": IndependentScalarParameter(-0.060, is_sampled=True, range=(-0.080, -0.045)),
        "tau_m": DerivedScalarParameter("C_m / g_leak"),
    },
    constraints=["tau_m < 0.1"],
)

t = np.linspace(0, 0.1, 200)

def simulate(ps):  # response to a 50 pA step
    return ps["E_L"] + 5e-11 / ps["g_leak"] * (1 - np.exp(-t / ps["tau_m"]))

recorded = simulate(bank.array_to_instance(np.array([5e-9, 1e-10, -0.070])))

def rms_mV(ps):
    return 1e3 * np.sqrt(np.mean((simulate(ps) - recorded) ** 2))

fit = minimize(bank, rms_mV, seed=1, maxfevals=1500)
fit.best      # ParameterSet, fixed and derived values included
fit.value     # its objective
fit.history   # DataFrame: parameters, iteration, objective, feasible
fit.stop      # why pycma stopped, e.g. {"tolfun": 1e-11}
```

- `x0` is where the search starts: `"default"` (each parameter's `value`),
  `"center"`, or a parameter set such as `bank.sample(seed=0)`.
- `sigma0` is the first step size as a fraction of each range (of the log range
  for `scale="log"`). Lower it when the start is already good.
- Other keyword arguments are pycma options: `maxfevals`, `maxiter`,
  `popsize`, `ftarget`, `tolfun` and so on.
- If a simulation fails, return NaN. It is ranked behind every other set.
- The same `seed` gives the same run. NumPy's global random state is not
  touched.

CMA-ES finds a local optimum. For an objective with many, run it from several
starting points and keep the best:

```python
starts = bank.design(8, method="sobol", seed=0)
fits = [minimize(bank, rms_mV, x0=bank.array_to_instance(x), seed=i, maxfevals=1500)
        for i, x in enumerate(bank.to_array(starts))]
best = min(fits, key=lambda f: f.value)
```

## Run simulations in parallel

`BankCMA` hands out one batch at a time, and you run it however you like:

```python
from concurrent.futures import ProcessPoolExecutor
from jscip.adapters.cma import BankCMA

if __name__ == "__main__":
    opt = BankCMA(bank, seed=0, popsize=32, maxfevals=5000)
    with ProcessPoolExecutor() as pool:
        while not opt.stop():
            batch = opt.ask()  # DataFrame, one parameter set per row
            rows = batch.to_dict("records")
            opt.tell(list(pool.map(rms_mV, rows)))
    print(opt.result().best)
```

Set `popsize` to at least the number of workers. A batch can be shorter than
`popsize`, or even empty, because sets that break a constraint are left out.
Always call `tell`, with one value per row. If results come back out of order,
pass a `pandas.Series` with the batch's index.

A `BankCMA` can be pickled to resume a long run, provided the bank can be:
write constraints as strings, not lambdas.

## Constraints

| `constraints=` | What happens | Use it when |
|---|---|---|
| `"penalty"` (default) | Sets that break a constraint are never simulated. CMA-ES ranks them last, the closest to a feasible set first. | Almost always. |
| `"cma_constrained"` | Every set is simulated. pycma's augmented Lagrangian (as in `cma.fmin_con2`) learns how strongly to penalize violations. | The simulator can run infeasible sets and the best fit lies on a constraint. |

A bank's constraints only answer yes or no, which tells the augmented
Lagrangian little. Pass `constraint_fn` to say by how much each one is broken,
especially when there is more than one. Return one number per constraint, at
most 0 when it holds:

```python
minimize(
    bank, rms_mV, seed=1, maxfevals=1500,
    constraints="cma_constrained",
    constraint_fn=lambda ps: [np.log10(ps["tau_m"] / 0.1)],  # tau_m < 0.1
)
```

`fit.best` always satisfies the constraints. It is `None` if no feasible set was
evaluated.

## Use pycma directly

`cma_options` gives the start point, step size and options for your own pycma
code, for example for restarts:

```python
import cma
from jscip.adapters.cma import cma_options

setup = cma_options(bank)
x, es = cma.fmin2(
    lambda z: rms_mV(bank.array_to_instance(setup.decode(z))),
    setup.x0, setup.sigma0, {**setup.options, "maxfevals": 1500}, restarts=2,
)
bank.array_to_instance(setup.decode(x))
```

pycma works in *search coordinates*, so convert with `setup.decode`, not
`bank.from_unit`. Float parameters use [0, 1]. Int and bool parameters use their
own values, because pycma rounds integer variables to whole numbers and on
[0, 1] could only ever reach the two ends of the range. This route does not
handle the bank's constraints.

## API

::: jscip.adapters.cma
