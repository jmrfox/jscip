"""Describe a cell's parameters in a bank, then draw samples from it.

Shows fixed, sampled and derived parameters, one sample as a ParameterSet,
many samples as a DataFrame, and default values.

Expected output: one sampled cell, a table of five cells, and the default
cell with an input resistance of 100 MOhm.
"""

from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank

bank = ParameterBank(
    {
        "g_L": IndependentScalarParameter(  # leak conductance, S
            1e-8, is_sampled=True, range=(5e-9, 2e-8)
        ),
        "C_m": IndependentScalarParameter(  # capacitance, F
            2e-10, is_sampled=True, range=(1e-10, 3e-10)
        ),
        "n_dend": IndependentScalarParameter(  # an int range gives whole numbers
            4, is_sampled=True, range=(2, 7)
        ),
        "E_L": IndependentScalarParameter(-0.070),  # fixed, V
        "R_in_MOhm": DerivedScalarParameter("1e-6 / g_L"),
        "tau_ms": DerivedScalarParameter("1e3 * C_m / g_L"),
    }
)

print("1. One sample is a ParameterSet:")
ps = bank.sample(seed=0)
print(f"   g_L = {ps['g_L']:.2e} S, n_dend = {ps['n_dend']}")
print(f"   tau = {ps['tau_ms']:.1f} ms")

print("\n2. Many samples are a DataFrame:")
print(bank.sample(5, seed=0).to_string(float_format="{:.3g}".format))

print("\n3. The default values, with nothing sampled:")
defaults = bank.get_default_values()
print(f"   R_in = {defaults['R_in_MOhm']:.0f} MOhm, tau = {defaults['tau_ms']:.0f} ms")

print("\n4. Change a fixed or default value:")
bank["E_L"].value = -0.065
print(f"   E_L = {bank.get_value('E_L')} V")
print("   sampled:", bank.sampled)
