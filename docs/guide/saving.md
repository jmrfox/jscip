# Saving and loading

Save a bank next to your results, so you always know which ranges, priors and constraints produced them.

```python
from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    ParameterBank,
)

bank = ParameterBank(
    {
        "g_L": IndependentScalarParameter(
            1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"
        ),
        "C_m": IndependentScalarParameter(1e-10),
        "tau_m": DerivedScalarParameter("C_m / g_L"),
    },
    constraints=["tau_m < 0.05"],
)

bank.to_json("cell.json")
loaded = ParameterBank.from_json("cell.json")
print(loaded.sample(3, seed=0).equals(bank.sample(3, seed=0)))
```

```text title="Output"
True
```

| Format | Save | Load |
| --- | --- | --- |
| JSON | `bank.to_json(path)` | `ParameterBank.from_json(path)` |
| YAML, with the `yaml` extra | `bank.to_yaml(path)` | `ParameterBank.from_yaml(path)` |
| Python dict | `bank.to_dict()` | `ParameterBank.from_dict(d)` |

Without a path, `to_json()` and `to_yaml()` only return the text. The `from_` methods also accept that text.

## Write a bank by hand

YAML is the easiest to edit. Leave out anything that has its default value:

```python
text = """
parameters:
  g_L: {type: scalar, value: 1e-8, is_sampled: true, range: [1e-9, 1e-7], scale: log}
  E_L:
    type: scalar
    value: -70.0
    is_sampled: true
    range: [-85.0, -55.0]
    distribution: {kind: normal, loc: -70.0, scale: 5.0}
  C_m: {type: scalar, value: 1e-10}
  tau_m: {type: derived, expression: C_m / g_L}
constraints:
  - tau_m < 0.05
"""
bank = ParameterBank.from_yaml(text)
print(bank.sampled, bank.constraints)
```

```text title="Output"
['g_L', 'E_L'] ['tau_m < 0.05']
```

## Functions are not saved

Expression strings are saved. Python functions are not, whether they define a derived parameter or a constraint. `to_json` raises an error so that you don't lose one by accident. To go ahead, leave them out and add them again after loading:

```python
def is_slow(ps):
    return ps["tau_m"] > 0.02


bank.add_parameter("slow", DerivedScalarParameter(is_slow))

text = bank.to_json(callables="skip")  # logs a warning that names "slow"
loaded = ParameterBank.from_json(text)
loaded.add_parameter("slow", DerivedScalarParameter(is_slow))
print(loaded.names)
```

```text title="Output"
['g_L', 'E_L', 'C_m', 'tau_m', 'slow']
```

## Files from other people

Loading never runs code from the file. A file can still describe something huge, such as a grid with billions of points, so read it before you use it.

## Saving samples

Samples are ordinary DataFrames, so use pandas: `df.to_csv("samples.csv")`, or `df.to_pickle(...)` if the bank has vector parameters, which CSV turns into text.
