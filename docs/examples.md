# Examples

Short scripts, each with its output. To run them, clone the repository:

```bash
git clone https://github.com/jmrfox/jscip.git
cd jscip
pip install ".[optuna,salib,bluepyopt,pymoo,cma,sbi]"
python examples/basics.py
```

For `sbi`, install PyTorch first, as the [extras table](getting-started.md#install) says. Otherwise pip may pick a large GPU build.

The first eight need no extras. For a longer walk-through, read the [tutorial](tutorial.md).

## Start here

### Basics

Fixed, sampled and derived parameters; samples as a `ParameterSet` or a `DataFrame`.

??? example "examples/basics.py"

    ```python
    --8<-- "examples/basics.py"
    ```

```text title="Output"
--8<-- "examples/output/basics.txt"
```

### Constraints

Three ways to write a constraint, and what happens when too few samples pass.

??? example "examples/constraints.py"

    ```python
    --8<-- "examples/constraints.py"
    ```

```text title="Output"
--8<-- "examples/output/constraints.txt"
```

### Derived parameters

Input resistance, time constant and length constant computed from sampled values.

??? example "examples/derived.py"

    ```python
    --8<-- "examples/derived.py"
    ```

```text title="Output"
--8<-- "examples/output/derived.txt"
```

### Vector parameters

One conductance per compartment, and two voltages that vary together.

??? example "examples/vector_parameters.py"

    ```python
    --8<-- "examples/vector_parameters.py"
    ```

```text title="Output"
--8<-- "examples/output/vector_parameters.txt"
```

### Priors and designs

Log scale, prior density, the unit cube, and Sobol, LHS and Halton designs.

??? example "examples/priors_and_designs.py"

    ```python
    --8<-- "examples/priors_and_designs.py"
    ```

```text title="Output"
--8<-- "examples/output/priors_and_designs.txt"
```

### Grids

Firing rate over a grid of conductance and current.

??? example "examples/hypergrid.py"

    ```python
    --8<-- "examples/hypergrid.py"
    ```

```text title="Output"
--8<-- "examples/output/hypergrid.txt"
```

### Merging banks

One bank per mechanism, joined into a cell.

??? example "examples/merge.py"

    ```python
    --8<-- "examples/merge.py"
    ```

```text title="Output"
--8<-- "examples/output/merge.txt"
```

### Saving and loading

JSON round trip, and what to do with Python functions.

??? example "examples/saving.py"

    ```python
    --8<-- "examples/saving.py"
    ```

```text title="Output"
--8<-- "examples/output/saving.txt"
```

### Recording a scan, and resuming it

A Hodgkin-Huxley scan written to a study, stopped halfway and resumed. Needs the `store` extra.

??? example "examples/study_hh_scan.py"

    ```python
    --8<-- "examples/study_hh_scan.py"
    ```

```text title="Output"
--8<-- "examples/output/study_hh_scan.txt"
```

## Fits and analysis

### SciPy: fit a voltage trace

No extra package. Searches the unit cube with differential evolution.

??? example "examples/scipy_fit.py"

    ```python
    --8<-- "examples/scipy_fit.py"
    ```

```text title="Output"
--8<-- "examples/output/scipy_fit.txt"
```

### Optuna: fit a voltage trace

Bayesian optimization that starts from a design. [Adapter page](adapters/optuna.md).

??? example "examples/optuna_fit_cell.py"

    ```python
    --8<-- "examples/optuna_fit_cell.py"
    ```

```text title="Example output"
--8<-- "examples/output/optuna_fit_cell.txt"
```

### BluePyOpt and DEAP: fit three features

The same cell fitted with two genetic algorithms. [BluePyOpt](adapters/bluepyopt.md) and [DEAP](adapters/deap.md) pages.

??? example "examples/bluepyopt_passive_cell.py"

    ```python
    --8<-- "examples/bluepyopt_passive_cell.py"
    ```

```text title="Example output"
--8<-- "examples/output/bluepyopt_passive_cell.txt"
```

### SALib: what controls the firing rate

Morris screening, then Sobol indices, on a Hodgkin-Huxley patch. [Adapter page](adapters/salib.md).

??? example "examples/salib_sensitivity.py"

    ```python
    --8<-- "examples/salib_sensitivity.py"
    ```

```text title="Example output"
--8<-- "examples/output/salib_sensitivity.txt"
```

### CMA-ES: fit a voltage trace

One call with `minimize`, then an ask-and-tell loop for parallel runs. [Adapter page](adapters/cma.md).

??? example "examples/cma_fit_cell.py"

    ```python
    --8<-- "examples/cma_fit_cell.py"
    ```

```text title="Example output"
--8<-- "examples/output/cma_fit_cell.txt"
```

### pymoo: trade firing rate against energy

NSGA-II finds the Pareto front between two goals that conflict. [Adapter page](adapters/pymoo.md).

??? example "examples/pymoo_rate_energy.py"

    ```python
    --8<-- "examples/pymoo_rate_energy.py"
    ```

```text title="Example output"
--8<-- "examples/output/pymoo_rate_energy.txt"
```

### sbi: infer a passive membrane

A posterior distribution over conductance and capacitance from one noisy recording. Takes about half a minute. [Adapter page](adapters/sbi.md).

??? example "examples/sbi_passive_membrane.py"

    ```python
    --8<-- "examples/sbi_passive_membrane.py"
    ```

```text title="Example output"
--8<-- "examples/output/sbi_passive_membrane.txt"
```

## The shared models

The fits and the grid import their neuron models from this file. It uses only NumPy.

??? example "examples/neuron_models.py"

    ```python
    --8<-- "examples/neuron_models.py"
    ```
