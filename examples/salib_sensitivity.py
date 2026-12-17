"""Which Hodgkin-Huxley parameters control the firing rate? (SALib)

Screens five parameters with Morris trajectories, then computes Sobol indices.

Expected output: g_Na and g_K matter most in both tables, and C_m hardly
matters.

Needs the salib extra.
"""

import sys
from importlib.util import find_spec

from neuron_models import hh_rate

from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank
from jscip.adapters import salib

if find_spec("SALib") is None:
    print("Skipped: this example needs the salib extra.")
    sys.exit(0)

S = IndependentScalarParameter
bank = ParameterBank(
    {
        # Maximal conductances in S/cm^2: log scale, so log-uniform priors.
        "g_Na": S(0.12, is_sampled=True, range=(0.06, 0.24), scale="log"),
        "g_K": S(0.036, is_sampled=True, range=(0.018, 0.072), scale="log"),
        "g_L": S(3e-4, is_sampled=True, range=(3e-5, 3e-3), scale="log"),
        # Leak reversal in V: a normal prior truncated to a plausible range.
        "E_L": S(
            -0.0544,
            is_sampled=True,
            range=(-0.065, -0.045),
            distribution={"kind": "normal", "loc": -0.0544, "scale": 0.003},
        ),
        "C_m": S(1e-6, is_sampled=True, range=(0.7e-6, 1.3e-6)),  # F/cm^2
        "I_stim": S(1e-5),  # fixed, A/cm^2
        "tau_m_ms": DerivedScalarParameter("1000 * C_m / g_L"),
    }
)


def firing_rate(df):
    """Spikes per second for every row of a design."""
    return hh_rate(**df.drop(columns="tau_m_ms"))


# 1. Morris: a cheap screening. mu_star is the mean size of the effect of
#    moving one parameter across its whole prior, in spikes per second.
design = salib.sample(bank, "morris", 20, seed=0)
print(f"1. Morris, {len(design)} runs")
print(salib.analyze(bank, "morris", firing_rate(design), design).round(1))

# 2. Sobol: the share of the rate's variance due to each parameter alone (S1)
#    and including its interactions (ST).
design = salib.sample(bank, "sobol", 128, seed=0)
rate = firing_rate(design)
indices = salib.analyze(bank, "sobol", rate, design)
print(f"\n2. Sobol, {len(design)} runs; rates {rate.min():.0f}-{rate.max():.0f} Hz")
print(indices.round(2))
