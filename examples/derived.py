"""Compute cell properties from sampled parameters.

Derived parameters can be expression strings or Python functions, can use
other derived parameters in any order, and can appear in constraints.

Expected output: the default cell's properties, then the spread of rheobase
over 1000 sampled cells whose time constant is 5 to 50 ms.
"""

import numpy as np

from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank


def length_constant_um(ps):
    """Electrotonic length constant of a dendrite, in micrometres."""
    return 1e4 * np.sqrt(ps["diam_um"] * 1e-4 / 4 * ps["R_m"] / ps["R_a"])


bank = ParameterBank(
    {
        # Uses R_in and tau_ms, which are declared further down.
        "rheobase_pA": DerivedScalarParameter("1e3 * (V_th - E_L) / R_in_MOhm"),
        "R_m": IndependentScalarParameter(  # membrane resistance, ohm cm2
            20000.0, is_sampled=True, range=(2e3, 1e5), scale="log"
        ),
        "diam_um": IndependentScalarParameter(2.0, is_sampled=True, range=(0.5, 5.0)),
        "area_cm2": IndependentScalarParameter(2e-4),
        "R_a": IndependentScalarParameter(150.0),  # axial resistance, ohm cm
        "C_m": IndependentScalarParameter(1.0),  # uF/cm2
        "E_L": IndependentScalarParameter(-70.0),  # mV
        "V_th": IndependentScalarParameter(-50.0),  # mV
        "R_in_MOhm": DerivedScalarParameter("1e-6 * R_m / area_cm2"),
        "tau_ms": DerivedScalarParameter("1e-3 * R_m * C_m"),
        "lambda_um": DerivedScalarParameter(length_constant_um),
    },
    constraints=["tau_ms >= 5 and tau_ms <= 50"],
)

print("1. The default cell:")
cell = bank.get_default_values()
for name in bank.derived_names:
    print(f"   {name} = {cell[name]:.4g}")

print("\n2. 1000 sampled cells:")
df = bank.sample(1000, seed=0)
print(df[["tau_ms", "rheobase_pA", "lambda_um"]].describe().loc[["min", "50%", "max"]])
