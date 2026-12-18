# Parameters and priors

A `ParameterBank` maps names to parameters. Each parameter is **fixed**, **sampled** or **derived**.

```python
from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    ParameterBank,
)

bank = ParameterBank(
    {
        "E_K": IndependentScalarParameter(-90.0),  # fixed
        "g_K": IndependentScalarParameter(
            0.036, is_sampled=True, range=(0.01, 0.1)
        ),  # sampled
        "E_L": IndependentScalarParameter(
            -65.0,
            is_sampled=True,
            range=(-80.0, -50.0),
            distribution={
                "kind": "normal",
                "loc": -65.0,
                "scale": 5.0,
            },  # with a prior
        ),
        "n_seg": IndependentScalarParameter(
            5, is_sampled=True, range=(1, 9)
        ),  # whole numbers
        "drive": DerivedScalarParameter("g_K * (E_L - E_K)"),  # derived
    }
)
print(bank.sample(3, seed=0).round(3))
```

```text title="Output"
    E_K    g_K     E_L  n_seg  drive
0 -90.0  0.067 -75.504      5  0.976
1 -90.0  0.034 -60.566      6  1.009
2 -90.0  0.014 -58.245      9  0.435
```

The first argument is the parameter's value. Fixed parameters always have it. For sampled ones it is the default, used by `get_default_values()`.

## Types

A parameter is a float, int or bool, and its type follows the first value you give it. Write `100.0`, not `100`, for a quantity that can take fractions:

```python
try:
    n = IndependentScalarParameter(100)
    n.value = 150.7
except ValueError as e:
    print(e)
```

```text title="Output"
Cannot assign 150.7 to an int parameter: it is not a whole number. Declare the parameter with a float value (e.g. 100.0) to store fractions.
```

You can also set the type yourself with `param_type="float"`.

## Priors

A sampled parameter needs a `range`, a `distribution` or both. The **prior** is how likely each value is before you see any data.

| You give | The prior is |
| --- | --- |
| a range | uniform over the range |
| a range and `scale="log"` | uniform over the decades (log-uniform) |
| an int value and a range | every whole number in the range, equally likely |
| a bool value | true or false, equally likely |
| a distribution | that distribution |
| a distribution and a range | the distribution, cut off at the range |

A distribution is a dict with a `kind`, so it can be saved:

| `kind` | Other keys | For |
| --- | --- | --- |
| `normal` | `loc`, `scale` | float |
| `lognormal` | `s`, `scale` | float |
| `uniform`, `loguniform` | `low`, `high` (or use the range) | float |
| `expon` | `scale` | float |
| `gamma` | `a`, `scale` | float |
| `beta` | `a`, `b` | float |
| `poisson` | `mu` | int |
| `binomial` | `n`, `p` | int |
| `randint` | `low`, `high`, both included | int |
| `bernoulli` | `p` | bool |
| `scipy` | `name`, `args`, `kwds` | any `scipy.stats` distribution |

The names follow `scipy.stats`: a lognormal's `s` is the standard deviation of the logarithm, and its `scale` is the median. You can also pass a frozen SciPy distribution, such as `stats.t(3, loc=-65, scale=5)`.

## Prior density

`log_prob` returns the log density of a parameter set under the prior, which Bayesian methods need. It is `-inf` outside a range or when a constraint fails.

```python
cell = bank.get_default_values()
print(round(bank.log_prob(cell), 2))

cell["g_K"] = 0.5  # outside its range
print(bank.log_prob(cell))
```

```text title="Output"
-2.31
-inf
```

- It accepts a `ParameterSet`, a list of them, a `DataFrame`, or an array of sampled values.
- Fixed and derived parameters add nothing.
- With constraints, the density is not rescaled for the part they remove. That does not matter to samplers such as MCMC, which only use ratios.
- The density is for the parameter's own value, also on a log scale. If your sampler moves in log or unit-cube coordinates, add the Jacobian of that change yourself.

## Reading and changing a bank

```python
print(bank.names)
print(bank.sampled)
print(bank.get_value("E_K"))

bank["E_K"].value = -85.0  # change a value
bank.add_parameter("C_m", IndependentScalarParameter(1.0))  # add a parameter
smaller = bank.copy()  # change a copy instead
smaller.parameters["n_seg"] = IndependentScalarParameter(
    5
)  # replace: now fixed
print(smaller.sampled)
```

```text title="Output"
['E_K', 'g_K', 'E_L', 'n_seg', 'drive']
['g_K', 'E_L', 'n_seg']
-90.0
['g_K', 'E_L']
```

To build a model from parts, `bank.merge(other)` adds another bank's parameters and constraints. See the [merging example](../examples.md#merging-banks).

For plots, give names in TeX with `ParameterBank(params, texnames={"g_K": r"$\bar g_K$"})` and read them from `bank.sampled_texnames`.

!!! tip "Shorter names"
    `IndependentParameter(value, ...)` and `DerivedParameter(function, ...)` pick the scalar or [vector](derived-and-vectors.md) class for you.
