# Derived and vector parameters

## Derived parameters

A derived parameter is computed from the others, so it is always up to date. Write it as an [expression](constraints.md#expressions) or a function:

```python
import numpy as np
from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    ParameterBank,
)


def length_constant_um(ps):
    return 1e4 * np.sqrt(ps["diam_um"] * 1e-4 / 4 * ps["R_m"] / ps["R_a"])


bank = ParameterBank(
    {
        "R_m": IndependentScalarParameter(
            20000.0, is_sampled=True, range=(5e3, 5e4), scale="log"
        ),  # ohm cm2
        "R_a": IndependentScalarParameter(150.0),  # ohm cm
        "diam_um": IndependentScalarParameter(2.0),
        "tau_ms": DerivedScalarParameter("1e-3 * R_m"),  # for 1 uF/cm2
        "lambda_um": DerivedScalarParameter(length_constant_um),
    }
)
print(bank.sample(2, seed=0).round(1))
```

```text title="Output"
       R_m    R_a  diam_um  tau_ms  lambda_um
0  21673.6  150.0      2.0    21.7      850.0
1   9305.9  150.0      2.0     9.3      557.0
```

- Expressions are fast and can be [saved](saving.md). Functions run once per row and cannot be saved.
- A derived parameter can use other derived parameters, in any order. A cycle raises an error.
- `DerivedScalarParameter(f, vectorized=True)` passes `f` the whole `DataFrame` at once, for speed.
- Constraints can use derived parameters.

Changing a value in a `ParameterSet` by hand does not recompute the derived ones. To get a consistent set, change the bank or go through an array:

```python
cell = bank.array_to_instance([10000.0])  # R_m, the only sampled parameter
print(cell["tau_ms"])
```

```text title="Output"
10.0
```

## Vector parameters

Use a vector for values that belong together, such as one conductance per compartment:

```python
from jscip import IndependentVectorParameter

bank = ParameterBank(
    {
        "g_h": IndependentVectorParameter(
            [1e-5, 3e-5, 1e-4],  # soma, middle, tip
            is_sampled=True,
            range=([1e-6, 3e-6, 1e-5], [1e-4, 3e-4, 1e-3]),  # lows, highs
            scale="log",
        ),
        "g_total": DerivedScalarParameter("sum(g_h)"),
    }
)
cell = bank.sample(seed=0)
print(cell["g_h"].shape, f"{cell['g_total']:.2e}")
print(bank.dim, bank.dim_names)
```

```text title="Output"
(3,) 4.13e-05
3 ['g_h[0]', 'g_h[1]', 'g_h[2]']
```

For the same range in every element, give two numbers: `range=(1e-6, 1e-3)`.

In a `ParameterSet` or `DataFrame`, each vector is one NumPy array. In plain arrays and optimizers, each element is its own column, such as `g_h[0]`.

### Correlated values

`distribution="mvnormal"` draws a multivariate normal, for values that vary together across cells:

```python
bank = ParameterBank(
    {
        "volts": IndependentVectorParameter(  # E_L and threshold, mV
            [-70.0, -50.0],
            is_sampled=True,
            range=([-90.0, -70.0], [-50.0, -30.0]),
            distribution="mvnormal",
            mean=[-70.0, -50.0],
            cov=np.array([[9.0, 7.2], [7.2, 9.0]]),  # correlation 0.8
        )
    }
)
volts = np.stack(bank.sample(2000, seed=0)["volts"])
print(round(np.corrcoef(volts.T)[0, 1], 1))
```

```text title="Output"
0.8
```

Draws outside the range are redrawn. Without `mean`, the middle of the range is used. These vectors do not work with designs or SALib, which need independent parameters.

### Derived vectors

`DerivedVectorParameter(function, output_shape)` computes an array. It takes a function, not an expression:

```python
from jscip import DerivedVectorParameter

bank.add_parameter(
    "volts_V",
    DerivedVectorParameter(lambda ps: ps["volts"] / 1000, output_shape=(2,)),
)
print(bank.get_default_values()["volts_V"])
```

```text title="Output"
[-0.07 -0.05]
```
