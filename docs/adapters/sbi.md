# Simulation-based inference with sbi

[`sbi`](https://sbi.readthedocs.io) estimates the posterior distribution of a simulator's parameters by training a neural network on simulations. `jscip.adapters.sbi` gives it the two things it needs from a `ParameterBank`: a prior and a simulator. It also turns posterior samples back into full parameter sets.

```bash
pip install "jscip[sbi]"
```

## Example: a passive membrane

Which leak conductance and capacitance explain a measured time constant and input resistance?

```python
import numpy as np
import torch
from sbi.inference import NPE

from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank
from jscip.adapters.sbi import make_simulator, samples_to_dataframe, to_sbi_prior

bank = ParameterBank(
    {
        # SI units: siemens and farads, each over two decades.
        "gL": IndependentScalarParameter(1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"),
        "cm": IndependentScalarParameter(1e-10, is_sampled=True, range=(1e-11, 1e-9), scale="log"),
        "tau": DerivedScalarParameter("cm / gL"),
    },
    constraints=["tau > 0.002"],
)

def simulate(ps):  # a ParameterSet, with tau computed
    clean = np.log10([ps["tau"], 1 / ps["gL"]])
    return clean + np.random.normal(scale=0.05, size=2)

prior = to_sbi_prior(bank, space="unit")
simulator = make_simulator(bank, simulate, space="unit")

theta = prior.sample((2000,))
x = simulator(theta)
inference = NPE(prior)
inference.append_simulations(theta, x).train()
posterior = inference.build_posterior()

x_observed = torch.tensor([-2.0, 8.0])            # 10 ms, 100 megaohm
samples = posterior.sample((1000,), x=x_observed)
df = samples_to_dataframe(bank, samples, space="unit")  # gL, cm and tau, in SI units
```

[`examples/sbi_passive_membrane.py`](https://github.com/jmrfox/jscip/blob/main/examples/sbi_passive_membrane.py) is a complete script.

## Choosing a space

Pass the same `space` to all three functions.

| `space` | `theta` holds | Use it when |
|---|---|---|
| `"raw"` (default) | the sampled values | parameters have similar sizes and linear scales, or a prior has no finite range |
| `"unit"` | `bank.to_unit` coordinates in `[0, 1]`, logarithmic for `scale="log"` | conductances span decades, or parameters differ by many orders of magnitude |

In unit space, `log_prob` includes the Jacobian of the map, so it is a proper density over `theta`. A log-uniform prior on a log-scale parameter is flat there. Every sampled parameter needs a finite range.

`make_simulator` and `samples_to_dataframe` raise a `ValueError` for `theta` outside the bank's bounds, which catches most mix-ups between the two spaces.

## Simulators

`make_simulator(bank, fn)` calls `fn` once per parameter set with a `ParameterSet`. With `batched=True` it calls `fn` once with a `DataFrame` of all the sets, which suits vectorized simulators. Both include fixed and derived parameters. The result is a float32 tensor with one row per set, and works with `sbi`'s `simulate_for_sbi`.

## What to know

- **Constraints are not renormalized.** `sample` redraws infeasible sets, and `log_prob` is `-inf` for them. The density of feasible sets is the unconstrained one, too low by a constant: the log of the feasible fraction. This does not change posterior samples, but it does shift an absolute evidence, so don't compare evidence between banks with different constraints.
- **Posterior samples satisfy the constraints.** `sbi` drops samples outside `prior.support`, which includes the constraints. If the posterior puts much of its mass on infeasible sets, this rejection gets slow.
- **Write constraints as expression strings** (`"tau > 0.002"`) where you can. They are evaluated for a whole batch at once, while a Python callable runs once per set, each time `sbi` checks the prior.
- **float32.** `sbi` works in float32. Densities are computed in float64, and samples are rounded without leaving the range.
- **Int and bool parameters** are sampled as whole numbers, but `sbi`'s networks treat every parameter as continuous. `log_prob`, the simulator and `samples_to_dataframe` round to the nearest whole number. A density estimator can still fit discrete values poorly, so consider fixing such parameters.
- **Seeds.** Prior samples follow `torch.manual_seed`.
- **The prior and the simulator copy the bank.** Build them again after you change it.

## Reference

::: jscip.adapters.sbi
