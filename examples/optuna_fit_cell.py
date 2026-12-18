"""Fit a small neuron model with Optuna's TPE sampler.

A one-compartment cell with a leak and a potassium conductance answers a
current step. We look for the conductances, capacitance and leak reversal
that reproduce a recorded voltage trace. Everything is in SI units, so the
conductances span decades around 1e-9 S.

Expected output: TPE improves on the best starting point, and the fitted
input resistance and time constant are close to the true ones.

Needs the optuna extra.
"""

import importlib.util
import sys

import numpy as np
from neuron_models import step_response

from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank
from jscip.adapters.optuna import (
    enqueue_design,
    make_objective,
    params_from_trial,
    study_to_dataframe,
)

if importlib.util.find_spec("optuna") is None:
    print("Skipped: this example needs the optuna extra.")
    sys.exit(0)

import optuna

bank = ParameterBank(
    {
        "g_leak": IndependentScalarParameter(
            1e-9, is_sampled=True, range=(1e-11, 1e-7), scale="log"
        ),
        "g_K": IndependentScalarParameter(
            1e-9, is_sampled=True, range=(1e-11, 1e-7), scale="log"
        ),
        "C_m": IndependentScalarParameter(
            5e-11, is_sampled=True, range=(1e-11, 1e-9), scale="log"
        ),
        "E_leak": IndependentScalarParameter(
            -0.060,
            is_sampled=True,
            range=(-0.080, -0.040),
            distribution={"kind": "normal", "loc": -0.060, "scale": 0.005},
        ),
        "E_K": IndependentScalarParameter(-0.090),  # fixed
        "R_in": DerivedScalarParameter("1 / (g_leak + g_K)"),
        "tau": DerivedScalarParameter("C_m * R_in"),
    },
    # Skip cells that are far too fast or too slow before simulating them.
    constraints=["tau > 0.001 and tau < 0.1"],
)

t = np.linspace(-0.05, 0.2, 500)  # the step starts at t = 0
I_STEP = 1e-10


def simulate(ps):
    """Voltage (V) of the cell during a current step."""
    v_rest = (ps["g_leak"] * ps["E_leak"] + ps["g_K"] * ps["E_K"]) * ps["R_in"]
    return step_response(t, ps["R_in"], ps["tau"], v_rest, I_STEP)


truth = bank.array_to_instance([3e-9, 2e-9, 1e-10, -0.058])
recording = simulate(truth)


def rms_error_mV(ps):
    return 1e3 * float(np.sqrt(np.mean((simulate(ps) - recording) ** 2)))


optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))

# Start from a design that follows the priors, then let TPE take over.
start = enqueue_design(study, bank, 32, seed=0)
study.optimize(make_objective(bank, rms_error_mV), n_trials=200)

trials = study_to_dataframe(bank, study)
best = params_from_trial(bank, study.best_trial)
print("trials:", trials["state"].value_counts().to_dict())
print(
    f"best of the {len(start)} design points: {trials.value[: len(start)].min():.2f} mV"
)
print(f"best after TPE: {study.best_value:.2f} mV")
for name in ("R_in", "tau"):
    print(f"{name}: fitted {best[name]:.3g}, true {truth[name]:.3g}")
assert bank.is_feasible(best)
