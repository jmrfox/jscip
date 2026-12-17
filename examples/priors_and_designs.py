"""Priors, log scale, seeded sampling, unit-cube maps, designs and saving.

A small Hodgkin-Huxley-style parameter space, as used when fitting neuron
models: conductances span decades (log scale), the leak reversal has a
normal prior, and a constraint keeps g_Na above g_K.
"""

import numpy as np

from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank

bank = ParameterBank(
    {
        "g_Na": IndependentScalarParameter(
            0.12, is_sampled=True, range=(0.01, 1.0), scale="log"
        ),
        "g_K": IndependentScalarParameter(
            0.036, is_sampled=True, range=(0.001, 0.1), scale="log"
        ),
        "E_L": IndependentScalarParameter(
            -54.3,
            is_sampled=True,
            range=(-75.0, -45.0),
            distribution={"kind": "normal", "loc": -60.0, "scale": 5.0},
        ),
        "n_seg": IndependentScalarParameter(5, is_sampled=True, range=(1, 9)),
        "T_ms": IndependentScalarParameter(500.0),  # fixed
        "ratio": DerivedScalarParameter("g_Na / g_K"),  # safe expression
    },
    constraints=["ratio > 3"],
)

# 1. Reproducible, vectorized sampling with batch rejection.
df = bank.sample(1000, seed=0)
print("1. sample(1000):", df.shape, "ratio > 3 everywhere:", bool((df.ratio > 3).all()))
print(df.dtypes.to_dict())

# 2. The array convention: sampled parameters only, in canonical order.
x = bank.to_array(df)
print("2. dim:", bank.dim, bank.dim_names, "array shape:", x.shape)

# 3. Prior density: truncated, renormalized, -inf on constraint violation.
lp = bank.log_prob(df)
print("3. log_prob of the first rows:", np.round(lp[:3], 3))

# 4. Unit cube for optimizers (log10 for log-scale parameters).
u = bank.to_unit(x)
print("4. to_unit range:", u.min().round(3), u.max().round(3))
assert np.allclose(bank.from_unit(u), x)

# 5. Space-filling designs mapped through each prior.
design = bank.design(64, method="sobol", seed=1)
print("5. Sobol design kept", len(design), "of 64 points after the constraint")
grid = bank.design(3, method="grid")
print("   3-point grid:", len(grid), "feasible points")

# 6. Save and load: the whole bank round-trips through JSON.
text = bank.to_json()
again = ParameterBank.from_json(text)
assert np.allclose(again.sample(5, seed=2).g_Na, bank.sample(5, seed=2).g_Na)
print("6. JSON round trip OK,", len(text), "characters")
