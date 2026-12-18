# Migrating from 0.1

Most 0.1 code runs unchanged on 0.2: the `from jscip import ...` names are the same. Check your code for the changes below. The [changelog](changelog.md) has the full list.

## Changes that raise an error

| In 0.1 | In 0.2 |
| --- | --- |
| `p.value = 150.7` on a parameter created with `100` stored 150.7 | Raises `ValueError`. Create it with `100.0` to allow fractions. |
| Arrays for `array_to_instance` and `log_prob` had one slot per parameter, unless `array_mode` was on | Arrays hold [sampled parameters only](guide/log-scale.md#arrays-hold-sampled-parameters-only), so their width is `bank.dim`. |
| A sampled parameter could have `low == high` | Use a fixed parameter: leave out `is_sampled=True`. |
| Unknown keys in a distribution were ignored | They raise `ValueError`. For `normal`, use `scale`, not `std`. |
| Any distribution worked with any type | `poisson`, `binomial` and `randint` need an int parameter, `bernoulli` a bool, and the others a float. |

## Changes to your results

These do not raise an error, so look for them.

- **Seeds.** `np.random.seed()` no longer affects jscip. Pass `seed=` or `rng=` to `sample`. Draws differ from 0.1 even with the same seed.
- **`log_prob` is a real density.** It used to return 0 inside the ranges. A uniform parameter on `(0, 2)` now adds `-log 2`.
- **Int parameters include the top of their range.** In 0.1 it was almost never drawn.
- **`mvnormal` vectors are redrawn, not clipped.** Values no longer pile up at the edges of the range.
- **Bool parameters read from arrays round at 0.5.** Any nonzero number used to mean true.
- **DataFrames keep int and bool columns**, which used to become floats.

## From 0.2 to 0.3

- A `loguniform` distribution turns on `scale="log"`. If you pass `scale="linear"` with it, remove that argument.
- In the Optuna adapter, `suggest` is now `params_from_trial`. The old name still works but warns.

## Worth adopting

- [Expression strings](guide/constraints.md#expressions) in place of lambdas: faster, and they can be saved.
- [`scale="log"`](guide/log-scale.md) for conductances and time constants.
- [`bank.design`](guide/sampling.md#designs) in place of your own Sobol or Latin hypercube code.
- [`bank.to_json`](guide/saving.md) to keep the bank with your results.
- [Adapters](adapters/index.md) in place of your own conversion code.
