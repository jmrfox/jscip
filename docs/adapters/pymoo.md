# pymoo: multi-objective optimization

Fitting a neuron model often has goals that conflict, such as matching a
firing rate while spending little energy. [pymoo](https://pymoo.org) searches
for the **Pareto front**: the parameter sets where improving one goal makes
another worse. This adapter lets pymoo's algorithms search a `ParameterBank`.

```bash
pip install "jscip[pymoo] @ git+https://github.com/jmrfox/jscip.git"
```

## Example

A leaky integrate-and-fire neuron should fire at 40 Hz for as little power as
possible. Its leak conductance and synaptic current span decades, and its
number of synapses is a whole number.

```python
import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank
from jscip.adapters.pymoo import (
    BankProblem,
    IntegerRepair,
    initial_population,
    result_to_dataframe,
)

bank = ParameterBank(
    {
        "g_L": IndependentScalarParameter(1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"),
        "i_syn": IndependentScalarParameter(1e-11, is_sampled=True, range=(1e-12, 1.8e-11), scale="log"),
        "n_syn": IndependentScalarParameter(10, is_sampled=True, range=(1, 50)),
        "C_m": IndependentScalarParameter(100e-12),
        "R_in_MOhm": DerivedScalarParameter("1e-6 / g_L"),
    },
    constraints=["R_in_MOhm <= 500"],
)

def objectives(ps):
    """Rate error (Hz) and power (W) for one parameter set."""
    drive = ps["n_syn"] * ps["i_syn"]
    v_inf, v_th, t_ref = drive / ps["g_L"], 15e-3, 2e-3
    rate = 0.0
    if v_inf > v_th:
        rate = 1 / (t_ref - ps["C_m"] / ps["g_L"] * np.log(1 - v_th / v_inf))
    return abs(rate - 40.0), drive * 70e-3 + ps["n_syn"] * 0.5e-12

problem = BankProblem(bank, objectives, n_obj=2)
algorithm = NSGA2(
    pop_size=100,
    sampling=initial_population(problem, 100, seed=1),
    repair=IntegerRepair(),
)
res = minimize(problem, algorithm, ("n_gen", 100), seed=1)
front = result_to_dataframe(bank, res, objective_names=["rate_err", "power"])
```

`front` has one row per trade-off, with every parameter (fixed and derived
ones too) followed by the objectives. The [gallery example](../examples.md#pymoo-trade-firing-rate-against-energy) is a
runnable version that evaluates each generation in one call.

## Objectives

- pymoo **minimizes**. Negate anything you want to maximize.
- By default the objective gets one `ParameterSet` and returns `n_obj`
  numbers. With `vectorized=True` it gets a `DataFrame` with one row per
  candidate and returns an `(n, n_obj)` array, which is much faster for
  models that can use it.
- Other keyword arguments go to pymoo's `Problem`. Use
  `replace_nan_values_by=1e6` if a simulation can fail and return NaN, and
  `elementwise_runner=` to evaluate candidates in parallel.

## Search space

With `space="unit"` (the default), pymoo searches `[0, 1]` for each parameter,
and `scale="log"` parameters are searched evenly across decades.
`space="raw"` searches the values themselves and ignores `scale`. Avoid it
for small SI values: pymoo's default crossover does nothing when two parents
differ by less than `1e-14`, which is 1% of a 1 pS conductance.

Give `initial_population` the problem, as above, so the points are in the right
space. Variables outside the problem's bounds raise a `ValueError`.

## Constraints

The bank's constraints become pymoo's inequality constraints `G`, where
`G <= 0` is feasible. pymoo prefers candidates with a smaller total
violation, so a real amount tells it which way to go.

| Constraint | Amount |
| --- | --- |
| `"a < b"`, `"a <= b"` | `a - b` |
| `"a > b"`, `"a >= b"` | `b - a` |
| `"a == b"` | <code>&#124;a - b&#124;</code> |
| `"0 < a < b"`, `"... and ..."` | the largest of the parts |
| `"... or ..."` | the smallest of the parts |
| `"a != b"`, other expressions | 1 if violated, else 0 |
| Python callables | 1 if violated, else 0 |

- Write constraints as expression strings where you can. With a callable,
  pymoo only learns that a candidate is invalid, not by how much.
- pymoo **adds the amounts up**, in the units you wrote them in. Next to a
  voltage in mV, a conductance difference of `1e-9` S counts for nothing.
  Write such constraints as ratios: `"g_K / g_Na < 1"`, not `"g_K < g_Na"`.
  Ratios also keep pymoo's default stopping rule working, which treats
  improvements below about `1e-8` as none. Better still, pass an explicit
  limit such as `("n_gen", 100)`.
- pymoo evaluates the objective for infeasible candidates too, so it must
  cope with them.
- Equality constraints are almost never met exactly by a continuous search.
  Use a tolerance, such as `"abs(a - b) < 0.1"`.
- Some algorithms, such as MOEA/D, refuse problems with constraints.
  `n_constr_from_bank=False` ignores the bank's constraints.
- With constraints, derived parameters are computed twice per candidate: for
  the objective and for the constraints. Callables behind them should be cheap
  and not random.

The amounts come from `ParameterBank.constraint_violations`, which you can
also call yourself.

## Integer parameters

Int and bool parameters are handled by rounding, not by pymoo's mixed
variables. That keeps pymoo's real-valued algorithms available. The objective,
the constraints and `result_to_dataframe` always see whole numbers. Adding
`repair=IntegerRepair()` to the algorithm rounds the population as well, so
pymoo can recognize and drop candidates that would evaluate the same.

`res.X` holds pymoo's own variables. Use `result_to_dataframe` to read it, or
`problem.to_values(res.X)` for the plain array of sampled values.

## Reference

::: jscip.adapters.pymoo
