# SALib: global sensitivity analysis

`jscip.adapters.salib` answers "which of my parameters matter?" It builds a design over a bank with [SALib](https://salib.readthedocs.io), you run your model on it, and it turns the outputs into sensitivity indices labelled with the bank's parameter names.

```bash
pip install "jscip[salib] @ git+https://github.com/jmrfox/jscip.git"
```

## Example: what sets a neuron's resting potential?

```python
from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter as S,
    ParameterBank,
)
from jscip.adapters import salib

bank = ParameterBank(
    {
        # Whole-cell conductances in siemens. They span decades, so use a log scale.
        "g_leak": S(1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"),
        "g_K": S(3e-9, is_sampled=True, range=(1e-10, 1e-8), scale="log"),
        # Leak reversal in volts, with a normal prior truncated to the range.
        "E_leak": S(
            -0.060,
            is_sampled=True,
            range=(-0.075, -0.045),
            distribution={"kind": "normal", "loc": -0.060, "scale": 0.005},
        ),
        "E_K": S(-0.090),  # fixed
        "R_in": DerivedScalarParameter(
            "1 / (g_leak + g_K)"
        ),  # derived, in ohms
    }
)

df = salib.sample(bank, "sobol", 1024, seed=0)  # 1024 * (3 + 2) rows

# Run your simulator once per row. This model has a closed form.
v_rest = (df.g_leak * df.E_leak + df.g_K * df.E_K) * df.R_in

salib.analyze(bank, "sobol", v_rest, df)
```

The result has one row per sampled parameter. `S1` is the share of the output's variance explained by that parameter alone, `ST` also counts its interactions, and the `_conf` columns are the half-widths of 95% bootstrap intervals:

| | `S1` | `S1_conf` | `ST` | `ST_conf` |
| --- | --- | --- | --- | --- |
| `g_leak` | 0.31 | 0.06 | 0.43 | 0.04 |
| `g_K` | 0.31 | 0.05 | 0.42 | 0.05 |
| `E_leak` | 0.26 | 0.05 | 0.28 | 0.03 |

Both conductances matter about equally, and they interact: their `ST` is well above their `S1`.

With a simulator that takes one set at a time, loop over the rows and keep their order: `Y = [simulate(ps) for _, ps in df.iterrows()]`. The [gallery example](../examples.md#salib-what-controls-the-firing-rate) runs a Hodgkin-Huxley model this way, with Morris screening followed by Sobol indices.

## Methods

`D` is `bank.dim`, the number of sampled dimensions. A vector parameter counts once per element, and is reported as `v[0]`, `v[1]`, and so on.

| `method` | `n` means | Model runs | `analyze` returns |
| --- | --- | --- | --- |
| `"sobol"` | base samples (a power of 2) | `n * (D + 2)` | `S1`, `ST` |
| `"sobol"` with `calc_second_order=True` | base samples | `n * (2 * D + 2)` | `S1`, `ST`; or, with `second_order=True`, a table of pairwise `S2` instead |
| `"morris"` | trajectories | `n * (D + 1)` | `mu`, `mu_star`, `sigma` |
| `"fast"` | runs per parameter (over `4 * M**2`, so 65 or more with the default `M=4`) | `n * D` | `S1`, `ST` (SALib warns that the `_conf` columns are unreliable here) |
| `"latin"` | runs | `n` | `S1` (RBD-FAST) |

Every index except `mu` and `sigma` also has a `_conf` column.

Start with `"morris"` and 10 to 50 trajectories. `mu_star` is the mean size of a parameter's effect: parameters whose `mu_star` is close to zero next to the others can be fixed. `mu` keeps the effect's sign, and a large `sigma` means that the effect is nonlinear or depends on other parameters. Then use `"sobol"` on the parameters that are left. `"latin"` is the choice when you can afford few runs and only need `S1`.

Second-order indices are off by default, unlike in SALib, because they nearly double the number of runs. Other options go straight to SALib: sampler options to `sample`, and analysis options such as `num_resamples` to `analyze`.

## Priors and log scale

Every prior works except `mvnormal` vectors, whose elements are correlated. SALib draws its design uniformly in the unit cube, and the adapter maps each coordinate through the parameter's inverse CDF. So:

- The indices describe the model's response **over the prior**. A wider range gives a parameter more influence.
- A `scale="log"` parameter with its default prior is analysed in log space: equal steps of the design multiply the parameter by equal factors. The values in the table stay in natural units.
- Morris effects (`mu`, `mu_star`) are changes in output over part of a prior's quantile range, scaled up to the full range. They are in the output's units for every parameter, so a conductance and a voltage compare directly.
- The exception is int and bool parameters with few values. Their whole jump happens within one Morris step, so their `mu`, `mu_star` and `sigma` come out too large: 1.5 times for a bool by default, and more with a higher `num_levels`. `sample` warns about those with fewer than 20 values. An effect near zero can still be trusted, so screening works, but compare them with other parameters using `"sobol"`.
- Morris designs include the very edge of each prior, so every parameter needs finite bounds. The adapter asks for a `range` when one is missing. A range that starts at 0 gives rows where the parameter is exactly 0, so use a positive lower bound if your model or a derived parameter divides by it.
- Int and bool parameters get whole values. Neighbouring design points may then share a value, so use more samples when the range is small.

## Constraints

A sensitivity design varies the parameters independently over the whole box, and its estimators need every row. Infeasible rows can't be dropped, so `sample` raises when the bank has constraints. You can:

- reparameterize so that the constraint always holds, for example, for `g_Na > g_K`, by sampling `g_K` and a ratio above 1 and deriving `g_Na` from them. This is the best fix;
- pass `constraints="warn"` to keep every row and see how many are infeasible, or `constraints="ignore"` to keep them silently. Your model must return a meaningful number for those rows too, and the indices then describe the unconstrained box.

## Keeping samples and outputs together

Sobol, Morris and FAST read meaning from the row order. `sample` stores the method, seed and options in `df.attrs`, and `analyze` rebuilds the design from them and compares it with the table you pass. It raises if rows were dropped or sorted, if a sampled or fixed value differs from the bank's, or if `Y` has the wrong length, a different index or non-finite values. It also raises if `Y` is constant, because there is no variance to explain (Morris returns zeros instead). It can't detect a plain array `Y` in the wrong order, or a change to a derived parameter.

`df.attrs` survives pickling, but not CSV. After reading a CSV file, take the `attrs` from a new call with the same bank, method, `n`, seed and options:

```python
import pandas as pd

df.assign(v_rest=v_rest).to_csv("samples.csv", index=False)

saved = pd.read_csv("samples.csv")
saved.attrs = salib.sample(bank, "sobol", 1024, seed=0).attrs
salib.analyze(bank, "sobol", saved["v_rest"], saved)  # checks the saved values
```

This needs an explicit `seed`, and the same SALib version if its sampler has changed. It doesn't work with vector parameters, which CSV stores as text; use pickle for those.

## Calling SALib yourself

`to_salib_problem(bank)` returns a SALib problem dict in the parameters' own units, for methods this adapter doesn't wrap:

```python
from SALib.sample import sobol

problem = salib.to_salib_problem(bank)  # dists: logunif, logunif, truncnorm
df = bank.array_to_dataframe(sobol.sample(problem, 256))
```

Analyse such a table with SALib too: this adapter's `analyze` only accepts tables from its own `sample`.

SALib has no equivalent for some priors, such as gamma, truncated lognormal, and any int or bool parameter. `to_salib_problem` raises for them. Use `space="unit"` instead, and map SALib's points with `from_salib_unit(bank, u)`. It refuses quantiles of exactly 0 or 1 where a prior has no finite edge.

## Reference

::: jscip.adapters.salib
