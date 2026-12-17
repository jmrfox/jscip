# Optuna

`jscip.adapters.optuna` runs [Optuna](https://optuna.org) studies (TPE, NSGA-II and Optuna's other samplers) over a `ParameterBank`. Your function receives a complete `ParameterSet`. The adapter handles the search space, the constraints and the results.

```bash
pip install ".[optuna]"     # from a clone of jscip; Optuna 4.0 or later
```

## Fit a cell

```python
import optuna
from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank
from jscip.adapters.optuna import (
    enqueue_design, make_objective, study_to_dataframe, suggest,
)

bank = ParameterBank(
    {
        # Siemens, spanning decades: searched on a log scale.
        "g_leak": IndependentScalarParameter(1e-9, is_sampled=True, range=(1e-11, 1e-7), scale="log"),
        "g_K": IndependentScalarParameter(1e-9, is_sampled=True, range=(1e-11, 1e-7), scale="log"),
        "C_m": IndependentScalarParameter(5e-11, is_sampled=True, range=(1e-11, 1e-9), scale="log"),
        "E_K": IndependentScalarParameter(-0.090),            # fixed
        "tau": DerivedScalarParameter("C_m / (g_leak + g_K)"),  # derived
    },
    constraints=["tau > 0.001 and tau < 0.1"],
)

def loss(ps):                       # ps is a full ParameterSet
    return abs(ps["tau"] - 0.02)    # run your simulation here

study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
enqueue_design(study, bank, 32, seed=0)
study.optimize(make_objective(bank, loss), n_trials=200)

best = suggest(bank, study.best_trial)   # the best ParameterSet
df = study_to_dataframe(bank, study)     # every trial, derived values included
```

[`examples/optuna_fit_cell.py`](https://github.com/jmrfox/jscip/blob/main/examples/optuna_fit_cell.py) fits a voltage trace this way.

## What carries over from the bank

| Bank | Optuna |
|---|---|
| float | `suggest_float(low, high)` |
| float with `scale="log"` | `suggest_float(low, high, log=True)` |
| int | `suggest_int(low, high)` |
| bool | `suggest_categorical([False, True])` |
| vector | one parameter per element: `"g_syn[0]"`, `"g_syn[1]"`, ... |
| fixed, derived | not seen by Optuna; filled in by the bank |

Every sampled parameter needs finite bounds. If its prior is unbounded, give it a `range`.

**Non-uniform priors do not carry over.** Optuna search spaces have only bounds and a scale, so a normal prior on a range is searched as if it were uniform there. To use the prior, start the study from it:

```python
enqueue_design(study, bank, 32, method="sobol", seed=0)   # or "lhs", "halton", "grid"
enqueue_design(study, bank, 32, method="prior", seed=0)   # random draws from bank.sample
```

The queued points run first. After them the sampler is free to move anywhere inside the bounds. A design drops points that break a constraint, so it may queue fewer than `n`; the returned `DataFrame` holds the queued points. Each call queues new trials, so don't repeat it when you resume a stored study.

## Constraints

`make_objective(bank, fn)` checks the constraints before it calls `fn`, so infeasible sets cost no simulation time. Choose what happens to them:

| `infeasible=` | Trial | Use with |
|---|---|---|
| `"prune"` (default) | pruned, no value | TPE, which learns from pruned trials |
| `"penalty"` | completed with the worst value (`inf` when minimizing, `-inf` when maximizing), or your `penalty=` | NSGA-II, which ignores pruned trials |

Samplers can also learn from the constraints themselves:

- **Optuna 5 and later:** `make_objective` reports them with `trial.set_constraint`. Nothing else is needed, and `study.best_trial` is always feasible.
- **Optuna 4:** pass them to the sampler, for example `TPESampler(constraints_func=constraints_func(bank))`. Optuna 5 still accepts this argument but warns that it is deprecated.

A jscip constraint is true or false, so a sampler sees how many are broken (1.0 each), not by how much.

## Several objectives

Return one value per direction:

```python
study = optuna.create_study(
    directions=["minimize", "minimize"], sampler=optuna.samplers.NSGAIISampler(seed=0)
)
study.optimize(
    make_objective(bank, lambda ps: (voltage_error(ps), rate_error(ps)), infeasible="penalty"),
    n_trials=500,
)
pareto = [suggest(bank, t) for t in study.best_trials]
```

`study_to_dataframe` then has a column per objective: `values_0` and `values_1`, or `values_<name>` after `study.set_metric_names`.

## Your own objective

To report intermediate values or add parameters that are not in the bank, call `suggest` yourself:

```python
def objective(trial):
    ps = suggest(bank, trial)
    if not bank.is_feasible(ps):
        raise optuna.TrialPruned()
    ...
```

## Reference

::: jscip.adapters.optuna
