"""Fit a passive cell to a voltage trace with scipy.optimize.

Needs no extra package. The optimizer searches the unit cube, so conductance
and capacitance are explored evenly across decades.

Expected output: the fitted values are within a few percent of the true ones,
and the remaining error is close to the 0.2 mV of noise.
"""

import numpy as np
from neuron_models import step_response
from scipy.optimize import differential_evolution

from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank

bank = ParameterBank(
    {
        "g_L": IndependentScalarParameter(
            1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"
        ),
        "C_m": IndependentScalarParameter(
            1e-10, is_sampled=True, range=(1e-11, 1e-9), scale="log"
        ),
        "E_L": IndependentScalarParameter(
            -0.065, is_sampled=True, range=(-0.080, -0.050)
        ),
        "R_in": DerivedScalarParameter("1 / g_L"),
        "tau_m": DerivedScalarParameter("C_m / g_L"),
    },
    constraints=["tau_m < 0.1"],
)

t = np.linspace(-0.02, 0.1, 121)  # the step starts at t = 0


def simulate(ps):
    return step_response(t, ps["R_in"], ps["tau_m"], ps["E_L"], I_step=-5e-11)


truth = bank.array_to_instance([5e-9, 1.5e-10, -0.070])
recording = simulate(truth) + np.random.default_rng(0).normal(0, 2e-4, t.size)


def loss(u):
    """RMS error in mV at a point of the unit cube."""
    ps = bank.array_to_instance(bank.from_unit(u))
    if not bank.is_feasible(ps):
        return 1e3
    return 1e3 * float(np.sqrt(np.mean((simulate(ps) - recording) ** 2)))


result = differential_evolution(loss, [(0, 1)] * bank.dim, rng=0, maxiter=40)
best = bank.array_to_instance(bank.from_unit(result.x))

print(f"RMS error: {result.fun:.2f} mV")
for name in ("g_L", "C_m", "E_L", "tau_m"):
    print(f"{name}: fitted {best[name]:.3g}, true {truth[name]:.3g}")
