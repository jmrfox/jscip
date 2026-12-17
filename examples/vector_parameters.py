"""Parameters that are arrays, such as one conductance per compartment.

Shows element-wise ranges, a correlated (multivariate normal) pair, a derived
vector, and how vectors appear in arrays and DataFrames.

Expected output: one conductance per dendritic compartment, a sampled
correlation close to 0.8, and five columns named after vector elements.
"""

import numpy as np

from jscip import (
    DerivedScalarParameter,
    DerivedVectorParameter,
    IndependentVectorParameter,
    ParameterBank,
)

bank = ParameterBank(
    {
        # h-conductance in three compartments, S/cm2: higher far from the soma.
        "g_h": IndependentVectorParameter(
            [1e-5, 3e-5, 1e-4],
            is_sampled=True,
            range=([1e-6, 3e-6, 1e-5], [1e-4, 3e-4, 1e-3]),
            scale="log",
        ),
        # Leak reversal and threshold in mV, which vary together across cells.
        "volts": IndependentVectorParameter(
            [-70.0, -50.0],
            is_sampled=True,
            range=([-90.0, -70.0], [-50.0, -30.0]),
            distribution="mvnormal",
            cov=np.array([[9.0, 7.2], [7.2, 9.0]]),
        ),
        "g_h_total": DerivedScalarParameter("sum(g_h)"),
        "g_h_profile": DerivedVectorParameter(
            lambda ps: ps["g_h"] / ps["g_h"].max(), output_shape=(3,)
        ),
    }
)

ps = bank.sample(seed=0)
print("1. One sample:")
print("   g_h =", np.array2string(ps["g_h"], precision=2))
print("   relative to the largest =", np.round(ps["g_h_profile"], 2))
print(f"   total = {ps['g_h_total']:.2e}")

df = bank.sample(2000, seed=0)
volts = np.stack(df["volts"])  # a DataFrame holds one array per cell
print("\n2. Correlation of E_L and V_th:", round(np.corrcoef(volts.T)[0, 1], 2))

print("\n3. Plain arrays get one column per element:")
print("  ", bank.dim_names, bank.to_array(df).shape)
