"""Priors, log scale, unit-cube maps and space-filling designs.

A Hodgkin-Huxley parameter space: conductances span decades (log scale), the
leak reversal has a normal prior, and a constraint keeps g_Na above 3 * g_K.

Expected output: shapes, log densities and the number of design points that
satisfy the constraint.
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
        "ratio": DerivedScalarParameter("g_Na / g_K"),
    },
    constraints=["ratio > 3"],
)

# The same seed gives the same draws.
df = bank.sample(1000, seed=0)
print("1. Sampled", df.shape, "- median g_Na:", round(df["g_Na"].median(), 3))

# Arrays hold the sampled parameters only, one column per name in dim_names.
x = bank.to_array(df)
print("2. Array", x.shape, "with columns", bank.dim_names)

# The log prior density; -inf outside a range or when a constraint fails.
print("3. log_prob:", np.round(bank.log_prob(df)[:3], 2))

# Optimizers search [0, 1]; log-scale parameters are spread over decades.
middle = bank.from_unit(np.full(bank.dim, 0.5))
print("4. The middle of the unit cube:", np.round(middle, 4))

# Designs cover the space more evenly than random draws.
for method in ("sobol", "lhs", "halton"):
    points = bank.design(64, method=method, seed=1)
    print(f"5. {method}: {len(points)} of 64 points satisfy the constraint")
