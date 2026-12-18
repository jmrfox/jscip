"""Fit a passive cell to a voltage trace with CMA-ES.

The cell's response to a current step depends on its leak conductance,
capacitance and resting potential. The first two span decades in SI units, so
the bank puts them on a log scale.

Expected output: an RMS error near the 0.2 mV of noise from both methods, and
fitted values close to the true ones.

Needs the cma extra.
"""

import importlib.util
import sys

import numpy as np
from neuron_models import step_response

from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank

if importlib.util.find_spec("cma") is None:
    print("Skipped: this example needs the cma extra")
    sys.exit()

from jscip.adapters.cma import BankCMA, minimize

bank = ParameterBank(
    {
        "g_leak": IndependentScalarParameter(  # S
            1e-7, is_sampled=True, range=(1e-10, 1e-6), scale="log"
        ),
        "C_m": IndependentScalarParameter(  # F
            1e-11, is_sampled=True, range=(1e-12, 1e-9), scale="log"
        ),
        "E_L": IndependentScalarParameter(  # V
            -0.060, is_sampled=True, range=(-0.080, -0.045)
        ),
        "I_step": IndependentScalarParameter(5e-11),  # A, fixed
        "tau_m": DerivedScalarParameter("C_m / g_leak"),  # s
    },
    constraints=["tau_m < 0.1"],
)

t = np.linspace(0, 0.1, 200)


def simulate(ps):
    return step_response(t, 1 / ps["g_leak"], ps["tau_m"], ps["E_L"], ps["I_step"])


truth = bank.array_to_instance(np.array([5e-9, 1e-10, -0.070]))
noise = np.random.default_rng(0).normal(0, 2e-4, t.size)
recorded = simulate(truth) + noise


def rms_mV(ps):
    return 1e3 * float(np.sqrt(np.mean((simulate(ps) - recorded) ** 2)))


# 1. One call: minimize a function of a ParameterSet.
fit = minimize(bank, rms_mV, seed=1, maxfevals=1500)
print(f"1. minimize: RMS error {fit.value:.3f} mV after {fit.evaluations} runs")
for name in bank.sampled:
    print(f"   {name}: fitted {fit.best[name]:.3g}, true {truth[name]:.3g}")
assert fit.value < 0.25

# 2. Ask/tell: run each batch however you like (a process pool, a cluster...).
opt = BankCMA(bank, seed=1, popsize=16, maxfevals=1500)
while not opt.stop():
    batch = opt.ask()  # DataFrame, one feasible parameter set per row
    opt.tell([rms_mV(row) for row in batch.to_dict("records")])
result = opt.result()
print(f"2. BankCMA: RMS error {result.value:.3f} mV, stopped by {result.stop}")

# 3. The history is a DataFrame of every candidate.
best_so_far = result.history.groupby("iteration")["objective"].min().cummin()
print("3. Best RMS error (mV) by iteration:")
print(best_so_far.iloc[::20].round(3).to_string())
