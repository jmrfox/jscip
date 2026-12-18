# API reference

Import the main classes from `jscip`:

```python
from jscip import (
    Constraint,
    ConstraintSamplingError,
    Expression,
    ParameterBank,
    ParameterSet,
    DerivedScalarParameter,
    DerivedVectorParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
    DerivedParameter,
    IndependentParameter,  # these pick the scalar or vector class
)
```

| Page | What is in it |
| --- | --- |
| [Bank](bank.md) | `ParameterBank`, `ParameterSet`, `ConstraintSamplingError` |
| [Parameters](parameters.md) | The independent and derived parameter classes |
| [Distributions](distributions.md) | The priors you can give a scalar parameter |
| [Constraints and expressions](constraints.md) | `Constraint`, `Expression` and the functions expressions can use |
| [Transforms](transforms.md) | The unit-cube maps |
| [Designs](design.md) | Sobol, Latin hypercube, Halton and grid designs |
| [Saving and loading](io.md) | The file format |
| [Runs and studies](runs.md) | `RunRecord` and `Study`, from `jscip.runs` |
| [Adapters](adapters.md) | Optuna, SALib, BluePyOpt, DEAP, pymoo, CMA-ES and sbi |

In day-to-day use you need only the bank and the parameter classes. The bank has a method for everything in the other modules.
