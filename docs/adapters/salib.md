# SALib: global sensitivity analysis

`jscip.adapters.salib` answers "which of my parameters matter?" It builds a design over a bank with [SALib](https://salib.readthedocs.io), you run your model on it, and it turns the outputs into sensitivity indices labelled with the bank's parameter names.

```bash
pip install "jscip[salib]"
```

## Example: what sets a neuron's resting potential?

```python
from jscip import DerivedScalarParameter, IndependentScalarParameter as S, ParameterBank
from jscip.adapters import salib

bank = ParameterBank({
    # Whole-cell conductances in siemens. They span decades, so use a log scale.
    "g_leak": S(1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"),
    "g_K": S(3e-9, is_sampled=True, range=(1e-10, 1e-8), scale="log"),
    # Leak reversal in volts, with a normal prior truncated to the range.
    "E_leak": S(-0.060, is_sampled=True, range=(-0.075, -0.045),
                distribution={"kind": "normal", "loc": -0.060, "scale": 0.005}),
    "E_K": S(-0.090),                                         # fixed
    "R_in": DerivedScalarParameter("1 / (g_leak + g_K)"),     # derived, in ohms
})

df = salib.sample(bank, "sobol", 1024, seed=0)   # 1024 * (3 + 2) rows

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

With a simulator that takes one set at a time, loop over the rows and keep their order: `Y = [simulate(ps) for _, ps in df.iterrows()]`. `examples/salib_sensitivity.py` runs a Hodgkin-Huxley model this way, with Morris screening followed by Sobol indices.

## Methods

`D` is `bank.dim`, the number of sampled dimensions. A vector parameter counts once per element, and is reported as `v[0]`, `v[1]`, and so on.

| `method` | `n` means | Model runs | `analyze` returns |
| --- | --- | --- | --- |
| `"sobol"` | base samples (a power of 2) | `n * (D + 2)` | `S1`, `ST` |
| `"sobol"` with `calc_second_order=True` | base samples | `n * (2 * D + 2)` | `S1`, `ST`; pairwise `S2` with `second_order=True` |
| `"morris"` | trajectories | `n * (D + 1)` | `mu`, `mu_star`, `sigma` |
| `"fast"` | runs per parameter (at least 65) | `n * D` | `S1`, `ST` (SALib warns that their `_conf` is unreliable) |
| `"latin"` | runs | `n` | `S1` (RBD-FAST) |

Start with `"morris"` and 10 to 50 trajectories to discard parameters that do nothing, then use `"sobol"` on the rest. Second-order indices are off by default, unlike in SALib, because they nearly double the number of runs. Other options go straight to SALib: sampler options to `sample`, and analysis options such as `num_resamples` to `analyze`.

## Priors and log scale

Every prior works except `mvnormal` vectors, whose elements are correlated. SALib draws its design uniformly in the unit cube, and the adapter maps each coordinate through the parameter's inverse CDF. So:

- The indices describe the model's response **over the prior**. A wider range gives a parameter more influence.
- A `scale="log"` parameter with its default prior is analysed in log space: equal steps of the design multiply the parameter by equal factors. Morris effects (`mu`, `mu_star`) are per full width of the prior, so they compare directly between a conductance and a voltage.
- Morris designs include the very edge of each prior, so every parameter needs finite bounds. The adapter asks for a `range` when one is missing.
- Int and bool parameters get whole values. Neighbouring design points may then share a value, so use more samples when the range is small.

## Constraints

A sensitivity design changes one parameter at a time across the whole box, and its estimators need every row. Infeasible rows can't be dropped, so `sample` raises when the bank has constraints. You can:

- reparameterize so that the constraint always holds, for example by sampling `g_K` and a ratio above 1, and deriving `g_Na`. This is the best fix;
- pass `constraints="warn"` to keep every row and see how many are infeasible, or `constraints="ignore"` to keep them silently. Your model must return a meaningful number for those rows too, and the indices then describe the unconstrained box.

## Keeping samples and outputs together

Sobol, Morris and FAST read meaning from the row order. `sample` stores the method, seed and options in `df.attrs`, and `analyze` rebuilds the design from them and compares it with the table you pass. It raises if rows were dropped, sorted or edited, if the bank changed, or if `Y` has the wrong length, a different index or non-finite values. It can't detect a plain array `Y` in the wrong order.

`df.attrs` survives pickling, but not CSV. After reading a CSV file, call `sample` again with the same bank, method, `n`, seed and options to get the design back.

## Calling SALib yourself

`to_salib_problem(bank)` returns a SALib problem dict in the parameters' own units, for methods this adapter doesn't wrap:

```python
from SALib.sample import sobol

problem = salib.to_salib_problem(bank)      # dists: logunif, logunif, truncnorm
df = bank.array_to_dataframe(sobol.sample(problem, 256))
```

SALib has no equivalent for some priors, such as gamma, truncated lognormal, and any int or bool parameter. `to_salib_problem` raises for them. Use `space="unit"` instead, and map SALib's points with `from_salib_unit(bank, u)`.

## Reference

::: jscip.adapters.salib
