# Sampling and designs

Use `sample` for random draws from the prior, and `design` for points that cover the space evenly.

| You want | Use |
| --- | --- |
| Random draws from the prior, such as simulations for inference | `bank.sample(n)` |
| Even coverage from few runs: a first look, or starting points for an optimizer | `bank.design(n, method="sobol")` |
| Any number of points, each parameter evenly covered | `bank.design(n, method="lhs")` |
| A sequence like Sobol, without the power-of-two rule | `bank.design(n, method="halton")` |
| Every combination, for 1 to 3 parameters | `bank.design(n, method="grid")` |

```python
from jscip import IndependentScalarParameter, ParameterBank

bank = ParameterBank(
    {
        "g_L": IndependentScalarParameter(
            1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"
        ),
        "E_L": IndependentScalarParameter(
            -70.0,
            is_sampled=True,
            range=(-85.0, -55.0),
            distribution={"kind": "normal", "loc": -70.0, "scale": 5.0},
        ),
        "C_m": IndependentScalarParameter(1e-10),
    },
)
```

## Random samples

```python
cell = bank.sample()  # one ParameterSet
df = bank.sample(1000, seed=0)  # a DataFrame with 1000 rows
print(df.shape)
```

```text title="Output"
(1000, 3)
```

The columns include fixed and derived parameters, so each row is a complete input for your model. If it takes one cell at a time, loop over the rows: `[simulate(row) for row in df.to_dict("records")]`.

## Seeds

The same seed and size give the same draws. Without a seed, every call differs. To draw several times from one stream, share a generator:

```python
import numpy as np

print(bank.sample(5, seed=1).equals(bank.sample(5, seed=1)))

rng = np.random.default_rng(1)
first = bank.sample(5, rng=rng)
second = bank.sample(5, rng=rng)  # continues the stream
print(first.equals(second))
```

```text title="Output"
True
False
```

`np.random.seed()` has no effect on jscip.

## Designs

A design follows the prior too: points are denser where the prior is, and log-scale parameters are spread over decades.

```python
points = bank.design(64, method="sobol", seed=0)
print(points.shape)
```

```text title="Output"
(64, 3)
```

- **Sobol** wants a power of two (64, 128, ...). SciPy warns otherwise.
- **Constraints** remove points, so you may get fewer than `n`. `drop_infeasible=False` keeps them all.
- **Correlated (`mvnormal`) vectors** have no design. Use `sample`.

### Grids

For a grid, `n` is the number of points **per parameter**, so the total grows fast: 5 points for 6 parameters is 15 625 runs. A parameter can set its own points:

```python
bank = ParameterBank(
    {
        "g_L": IndependentScalarParameter(
            1e-8,
            is_sampled=True,
            range=(1e-9, 1e-7),
            scale="log",
            grid_points=3,
        ),
        "I_stim": IndependentScalarParameter(
            0.1, is_sampled=True, range=(0.0, 1.0), grid_points=[0.1, 0.2, 0.5]
        ),
    }
)
grid = bank.design(5, method="grid")  # 5 is for parameters without grid_points
print(len(grid), grid["g_L"].unique())
```

```text title="Output"
9 [1.e-09 1.e-08 1.e-07]
```

Grids use a constant factor between points for `scale="log"`. `grid_scale` overrides that for one parameter. `bank.compute_hypergrid()` returns the same kind of grid as a list of `ParameterSet`s; it ignores constraints and keeps parameters without `grid_points` at their default.
