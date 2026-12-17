# Log scale and the unit cube

Use `scale="log"` for any positive parameter whose range covers a factor of ten or more, such as a conductance or a time constant. The search then spends equal effort on each decade.

```python
from jscip import IndependentScalarParameter, ParameterBank


def share_below_10nS(**options):
    bank = ParameterBank(
        {
            "g": IndependentScalarParameter(
                1e-8, is_sampled=True, range=(1e-9, 1e-7), **options
            )
        }
    )
    return (bank.sample(10_000, seed=0)["g"] < 1e-8).mean()


print(f"linear: {share_below_10nS():.0%} of samples in the lower decade")
print(
    f"log:    {share_below_10nS(scale='log'):.0%} of samples in the lower decade"
)
```

```text title="Output"
linear: 9% of samples in the lower decade
log:    50% of samples in the lower decade
```

A log scale changes three things:

- the default prior is log-uniform;
- grids are spaced by a constant factor;
- `to_unit` and `from_unit` work in `log10`.

The values you read and write stay in natural units. Log-scale parameters must be floats with a positive value and range. A `loguniform` distribution turns the log scale on by itself.

## The unit cube

Optimizers work best when every parameter has the same size. `to_unit` maps the sampled parameters to numbers from 0 to 1, and `from_unit` maps them back.

```python
import numpy as np

bank = ParameterBank(
    {
        "g_L": IndependentScalarParameter(
            1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"
        ),
        "E_L": IndependentScalarParameter(
            -70.0, is_sampled=True, range=(-80.0, -60.0)
        ),
        "C_m": IndependentScalarParameter(
            1e-10
        ),  # fixed, so not part of the array
    }
)
x = bank.from_unit(np.array([0.5, 0.25]))
print(x)
print(bank.to_unit(x))
```

```text title="Output"
[ 1.0e-08 -7.5e+01]
[0.5  0.25]
```

- Both accept one point, shape `(dim,)`, or many, shape `(n, dim)`.
- Int and bool parameters are rounded to a whole number.
- Every sampled parameter needs finite bounds, so give a `range` to one with an unbounded prior.
- The map uses the range and the scale only. It does not follow a `normal` or other prior; [designs](sampling.md#designs) do.

[Getting started](../getting-started.md#4-fit) fits a cell this way with SciPy. The [adapters](../adapters/index.md) do the mapping for you.

## Arrays hold sampled parameters only

Wherever jscip reads or returns a plain NumPy array, it has one column per sampled parameter, in the bank's order. Fixed and derived parameters are left out, and filled in when you convert back.

```python
print(bank.dim, bank.dim_names)
print(bank.lower_bounds, bank.upper_bounds)

cell = bank.array_to_instance(x)  # one full ParameterSet
df = bank.array_to_dataframe(x[None, :])  # or a DataFrame, from shape (n, dim)
print(cell["C_m"])
```

```text title="Output"
2 ['g_L', 'E_L']
[ 1.e-09 -8.e+01] [ 1.e-07 -6.e+01]
1e-10
```

`bank.to_array(...)` goes the other way, from a `ParameterSet` or `DataFrame`. `ParameterBank(..., array_mode=True)` makes `sample` and `design` return these arrays directly.

For optimizers that need to know more, `bank.log_scale_mask` and `bank.integer_mask` mark the log-scale and whole-number columns.
