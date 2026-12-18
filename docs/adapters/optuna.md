# Optuna

`jscip.adapters.optuna` runs [Optuna](https://optuna.org) studies (TPE, NSGA-II and Optuna's other samplers) over a [`ParameterBank`](../guide/parameters.md). Your function receives a complete `ParameterSet`. The adapter handles the search space, the constraints and the results.

```bash
pip install "jscip[optuna] @ git+https://github.com/jmrfox/jscip.git"
```

This needs Optuna 4.0 or later.

## Quick start

This toy loss only looks at the membrane time constant, so many conductance pairs fit equally well. Put your simulation in its place.

```python
import optuna
from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    ParameterBank,
)
from jscip.adapters.optuna import (
    enqueue_design,
    make_objective,
    params_from_trial,
    study_to_dataframe,
)

bank = ParameterBank(
    {
        # Siemens, spanning decades: searched on a log scale.
        "g_leak": IndependentScalarParameter(
            1e-9, is_sampled=True, range=(1e-11, 1e-7), scale="log"
        ),
        "g_K": IndependentScalarParameter(
            1e-9, is_sampled=True, range=(1e-11, 1e-7), scale="log"
        ),
        "C_m": IndependentScalarParameter(
            5e-11, is_sampled=True, range=(1e-11, 1e-9), scale="log"
        ),
        "E_K": IndependentScalarParameter(-0.090),  # fixed
        "tau": DerivedScalarParameter("C_m / (g_leak + g_K)"),  # derived
    },
    constraints=["tau > 0.001 and tau < 0.1"],
)


def loss(ps):  # ps is a full ParameterSet
    return abs(ps["tau"] - 0.02)


study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
enqueue_design(
    study, bank, 32, seed=0
)  # first trials: points that follow the priors
study.optimize(make_objective(bank, loss), n_trials=200)

best = params_from_trial(bank, study.best_trial)  # the best ParameterSet
df = study_to_dataframe(
    bank, study
)  # one row per trial, derived values included
```

`params_from_trial` on a finished trial reads back that trial's values; it does not ask for new ones. `study_to_dataframe` leaves out trials that never got all their parameters (still queued, or failed early) and failed trials whose derived values cannot be computed. It raises an error if a completed trial lacks one of the bank's parameters.

The [gallery example](../examples.md#optuna-fit-a-voltage-trace) fits a voltage trace this way.

## What carries over from the bank

| Bank | Optuna |
|---|---|
| float | `suggest_float(low, high)` |
| float with `scale="log"` or a `loguniform` prior | `suggest_float(low, high, log=True)` |
| int | `suggest_int(low, high)` |
| bool | `suggest_categorical([False, True])` (only the values its range allows) |
| vector | one parameter per element: `"g_syn[0]"`, `"g_syn[1]"`, ... |
| fixed, derived | not seen by Optuna; filled in by the bank |

Every sampled parameter needs finite bounds. If its prior is unbounded, give it a `range`.

**Non-uniform priors do not carry over.** Optuna search spaces have only bounds and a scale, so a normal prior on a range is searched as if it were uniform there. The exception is a `loguniform` prior, which a log scale expresses exactly. For a wide `lognormal` prior, set `scale="log"` and a positive `range` so that small values are searched properly. To use the prior, start the study from it:

```python
enqueue_design(study, bank, 32, method="sobol", seed=0)  # or "lhs", "halton"
enqueue_design(study, bank, 3, method="grid")  # 3 points per dimension
enqueue_design(
    study, bank, 32, method="prior", seed=0
)  # random draws from bank.sample
```

The queued points run first and count towards `n_trials`. After them the sampler is free to move anywhere inside the bounds.

- Sobol, LHS and Halton designs cover the space more evenly than random draws. Sobol is a good default.
- For `"grid"`, `n` is the number of points **per dimension**, so the number of trials grows as `n ** dim`.
- A design drops points that break a constraint, so it may queue fewer than `n`; the returned `DataFrame` holds the queued points. If no point is left, it raises `ValueError`. `"prior"` redraws instead, and always queues `n`.
- A bank with an `"mvnormal"` vector needs `method="prior"`.
- Each call queues new trials, so don't repeat it when you resume a stored study.

## Constraints

`make_objective(bank, fn)` checks the constraints before it calls `fn`, so infeasible sets cost no simulation time. Choose what happens to them:

| `infeasible=` | Trial | Use with |
|---|---|---|
| `"prune"` (default) | pruned, no value | TPE, which learns from pruned trials |
| `"penalty"` | completed with the worst value (`inf` when minimizing, `-inf` when maximizing), or your `penalty=` | NSGA-II, which ignores pruned trials |

Samplers can also learn from the constraints themselves:

- **Optuna 5 and later:** `make_objective` reports them with `trial.set_constraint`, so the sampler needs no extra argument and `study.best_trial` is always feasible.
- **Optuna 4:** pass them to the sampler, for example `TPESampler(constraints_func=constraints_func(bank))`, with `constraints_func` from `jscip.adapters.optuna`. Optuna 5 still accepts this argument but warns that it is deprecated.

A jscip constraint is true or false, so a sampler sees how many are broken (1.0 each), not by how much.

## Several objectives

Return one value per direction. Here `voltage_error` and `rate_error` stand for your own functions of a `ParameterSet`:

<!-- docs-test: skip (voltage_error and rate_error are the reader's own functions) -->
```python
study = optuna.create_study(
    directions=["minimize", "minimize"],
    sampler=optuna.samplers.NSGAIISampler(seed=0),
)
study.optimize(
    make_objective(
        bank,
        lambda ps: (voltage_error(ps), rate_error(ps)),
        infeasible="penalty",
    ),
    n_trials=500,
)
pareto = [params_from_trial(bank, t) for t in study.best_trials]
```

`study_to_dataframe` then has a column per objective: `values_0` and `values_1`, or `values_<name>` after `study.set_metric_names`.

## Your own objective

To report intermediate values or add parameters that are not in the bank, call `params_from_trial` yourself. On a running trial it asks Optuna for every sampled parameter:

```python
def objective(trial):
    ps = params_from_trial(bank, trial)
    if not bank.is_feasible(ps):
        raise optuna.TrialPruned()
    ...
```

This version does not report the constraints to Optuna. On Optuna 5, call `trial.set_constraint` if your sampler should learn from them. `study_to_dataframe` shows the bank's parameters only; use `study.trials_dataframe()` to see extra ones.

## Reference

::: jscip.adapters.optuna
