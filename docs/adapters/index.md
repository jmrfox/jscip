# Adapters

An adapter connects a bank to an optimizer or analysis tool. You keep one description of your parameters and change only the tool. The adapter passes on the bounds, log scales and constraints, and turns the results back into full parameter sets.

## Which tool for which job

| You want to | Method | Adapter | Runs you need |
| --- | --- | --- | --- |
| Find which parameters matter, before a fit | Sensitivity analysis | [SALib](salib.md) | about 10 to 1000 per parameter |
| Fit a slow model, with seconds or more per run | Bayesian (TPE) | [Optuna](optuna.md) | hundreds |
| Fit a neuron model to several features at once | Genetic algorithm (GA) | [BluePyOpt](bluepyopt.md) | thousands, in parallel |
| Write your own evolutionary algorithm | Genetic algorithm (GA) | [DEAP](deap.md) | thousands, in parallel |
| See the trade-off between goals that conflict | Multi-objective (NSGA-II) | [pymoo](pymoo.md), or [Optuna](optuna.md#several-objectives) | hundreds to thousands |
| Fit one loss over continuous parameters, with runs in parallel batches | CMA-ES | [CMA-ES](cma.md) | hundreds to thousands |
| Get a distribution over parameters, not one best fit | Simulation-based inference (SBI) | [sbi](sbi.md) | thousands |
| Fit a fast model with no extra package | Differential evolution | [SciPy](../getting-started.md#4-fit), no adapter | thousands |

The numbers are rough. Harder problems and more parameters need more runs.

**Not sure?** Start with Optuna. It copes with few runs, whole-number parameters and constraints. If you can run many simulations in parallel and score several features, use BluePyOpt.

## What you write

Each adapter asks for one function: it takes a `ParameterSet` and returns an error, or a list of errors. Sensitivity analysis works the other way round: it gives you a table of parameter sets, and you return one output per row.

## What carries over

| | Optuna | SALib | BluePyOpt | DEAP | pymoo | CMA-ES | sbi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Log scale | yes | yes | yes | yes | yes | yes | yes, with `space="unit"` |
| Whole numbers and bools | yes | yes, rounded | yes, rounded | yes, rounded | yes, rounded | yes | yes, rounded |
| Prior | starting points only | yes | pass your own starting points | starting points only | starting points only | no: starts from `x0`, the default values unless you pass a set | yes: it is the prior |
| Constraints | cells that break one are not simulated | must be handled first | cells that break one get a penalty | you check them | by how much each is broken | cells that break one are not simulated | part of the prior |

An optimizer's search uses the range, not the shape of the prior. The pages say how to start the search from the prior.

## Any other tool

Most tools need only bounds and a function of an array. Use the unit cube, as [Getting started](../getting-started.md#4-fit) does with SciPy:

```text
bounds   [(0, 1)] * bank.dim
decode   bank.array_to_instance(bank.from_unit(u))
check    bank.is_feasible(ps)
```
