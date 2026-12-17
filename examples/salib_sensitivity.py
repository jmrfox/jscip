"""Which Hodgkin-Huxley parameters control the firing rate? (SALib)

Screens five parameters with Morris trajectories, then computes Sobol indices.
Needs the optional extra: pip install jscip[salib]
"""

import sys
from importlib.util import find_spec

import numpy as np
import pandas as pd

from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank
from jscip.adapters import salib

if find_spec("SALib") is None:
    print("Skipped: this example needs SALib (pip install jscip[salib]).")
    sys.exit(0)

S = IndependentScalarParameter
bank = ParameterBank(
    {
        # Maximal conductances in S/cm^2: log scale, so log-uniform priors.
        "g_Na": S(0.12, is_sampled=True, range=(0.06, 0.24), scale="log"),
        "g_K": S(0.036, is_sampled=True, range=(0.018, 0.072), scale="log"),
        "g_L": S(3e-4, is_sampled=True, range=(3e-5, 3e-3), scale="log"),
        # Leak reversal in mV: a normal prior truncated to a plausible range.
        "E_L": S(
            -54.4,
            is_sampled=True,
            range=(-65.0, -45.0),
            distribution={"kind": "normal", "loc": -54.4, "scale": 3.0},
        ),
        "C_m": S(1e-6, is_sampled=True, range=(0.7e-6, 1.3e-6)),  # F/cm^2
        "I_stim": S(1e-5),  # fixed, A/cm^2
        "tau_m_ms": DerivedScalarParameter("1000 * C_m / g_L"),
    }
)


def firing_rate(p: pd.DataFrame, t_ms: float = 200.0, dt: float = 0.05) -> np.ndarray:
    """Spikes per second of a Hodgkin-Huxley patch, for every row at once.

    Uses exponential Euler steps, which stay stable for every parameter set.
    """
    g_na, g_k, g_l = (1e3 * p[k].to_numpy() for k in ("g_Na", "g_K", "g_L"))  # mS
    e_l, c, i_stim = p.E_L.to_numpy(), 1e6 * p.C_m.to_numpy(), 1e6 * p.I_stim.to_numpy()
    v = np.full(len(p), -65.0)
    m, h, n = np.full_like(v, 0.05), np.full_like(v, 0.6), np.full_like(v, 0.32)
    spikes = np.zeros(len(p))
    for _ in range(int(t_ms / dt)):
        # x / (1 - exp(-x)), which is 1 at x = 0
        xm, xn = (v + 40) / 10 + 1e-9, (v + 55) / 10 + 1e-9
        a_m, b_m = xm / -np.expm1(-xm), 4 * np.exp(-(v + 65) / 18)
        a_n, b_n = 0.1 * xn / -np.expm1(-xn), 0.125 * np.exp(-(v + 65) / 80)
        a_h, b_h = 0.07 * np.exp(-(v + 65) / 20), 1 / (1 + np.exp(-(v + 35) / 10))
        m = relax(m, a_m / (a_m + b_m), a_m + b_m, dt)
        h = relax(h, a_h / (a_h + b_h), a_h + b_h, dt)
        n = relax(n, a_n / (a_n + b_n), a_n + b_n, dt)
        na, k = g_na * m**3 * h, g_k * n**4
        g = na + k + g_l
        v_new = relax(v, (na * 50 - k * 77 + g_l * e_l + i_stim) / g, g / c, dt)
        spikes += (v < 0) & (v_new >= 0)
        v = v_new
    return 1000 * spikes / t_ms


def relax(x: np.ndarray, target: np.ndarray, rate: np.ndarray, dt: float) -> np.ndarray:
    """Exact step of dx/dt = rate * (target - x)."""
    return target + (x - target) * np.exp(-rate * dt)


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
