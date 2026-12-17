# Constraints and expressions

A constraint is a condition that a valid parameter set must meet. Sampling, designs and adapters respect it.

```python
from jscip import IndependentScalarParameter, ParameterBank

bank = ParameterBank(
    {
        "g_Na": IndependentScalarParameter(
            0.12, is_sampled=True, range=(0.01, 1.0), scale="log"
        ),
        "g_K": IndependentScalarParameter(
            0.036, is_sampled=True, range=(0.001, 0.1), scale="log"
        ),
    },
    constraints=["g_Na > 3 * g_K"],
)
df = bank.sample(1000, seed=0)
print((df["g_Na"] > 3 * df["g_K"]).all())
```

```text title="Output"
True
```

## Three ways to write one

| Form | Speed | Can be saved |
| --- | --- | --- |
| An expression string: `"g_Na > 3 * g_K"` | fast | yes |
| `Constraint(f, vectorized=True)`, where `f` takes a `DataFrame` and returns one bool per row | fast | no |
| A function that takes a `ParameterSet` and returns a bool | slow: one call per row | no |

Start with a string, and use a function when the condition needs real code:

```python
from jscip import Constraint

bank.add_constraint(
    Constraint(lambda df: df["g_Na"] + df["g_K"] < 0.5, vectorized=True)
)
bank.add_constraint(lambda ps: bool(ps["g_K"] > 0.002))
```

## Expressions

Expression strings work in constraints and in [derived parameters](derived-and-vectors.md). They can use:

- parameter names, numbers, `pi` and `e`;
- `+ - * / // % **`, comparisons (also chained: `0 < x < 1`), `and`, `or`, `not`;
- `x if condition else y`;
- `abs sqrt exp log log10 log2 sin cos tan tanh arctan floor ceil round min max where`;
- `sum mean norm` (and `min max`) to reduce a vector parameter to one number.

`log` is the natural logarithm. A parameter named `e` or `pi` wins over the constant.

Anything else is an error, including attribute access and indexing. jscip checks the string itself and never passes it to `eval`, so loading a bank from a file cannot run code.

```python
try:
    bank.add_constraint("__import__('os').getcwd() == 'x'")
except ValueError as e:
    print("rejected:", type(e).__name__)
```

```text title="Output"
rejected: ValueError
```

## Check a parameter set

```python
cell = bank.get_default_values()
print(bank.is_feasible(cell))  # all constraints at once
cell["g_Na"] = 0.05
print(bank.evaluate_constraints(cell))  # one answer per constraint
```

```text title="Output"
True
[False  True  True]
```

Both also take a `DataFrame` or an array and then return one row per parameter set. They check constraints only. `log_prob` also checks the ranges.

## When too few samples pass

jscip draws batches and keeps the sets that pass. If it needs more than `max_attempts` draws per requested set (100 by default), it stops:

```python
from jscip import ConstraintSamplingError

bank.add_constraint("g_Na < 0.0101")
try:
    bank.sample(10, seed=0)
except ConstraintSamplingError as e:
    print(f"{e.accepted} of {e.drawn} draws passed")
```

```text title="Output"
0 of 1000 draws passed
```

Narrow the ranges first. You can also rewrite the model so that the constraint always holds. For `g_Na > 3 * g_K`, sample `g_K` and a `ratio` from 3 to 30, and derive `g_Na` as `"ratio * g_K"`. If the constraint really is that strict, raise the budget with `ParameterBank(..., max_attempts=10_000)`.
