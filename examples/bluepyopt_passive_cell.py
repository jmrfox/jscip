"""Fit a passive cell with BluePyOpt, then with plain DEAP.

The "recording" is three features of a cell with a leak and an h-type
conductance: input resistance, membrane time constant and resting potential.
They have closed forms, so no simulator is needed. Values are in SI units.

Expected output: the three best cells of each method, with g_leak near 8e-9,
g_h near 2e-9 and C_m near 2e-10.

Needs the bluepyopt extra, which includes DEAP.
"""

import random
import sys

import numpy as np

from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank

try:
    from bluepyopt.deapext.optimisations import IBEADEAPOptimisation
    from deap import algorithms, base, tools

    from jscip.adapters.bluepyopt import BankEvaluator, hof_to_dataframe
    from jscip.adapters.deap import individual_to_instance, register_bank
except ImportError as e:
    print(f"Skipped: {e}")
    sys.exit(0)

bank = ParameterBank(
    {
        # Conductances and capacitance span decades: search them in log10.
        "g_leak": IndependentScalarParameter(
            5e-9, is_sampled=True, range=(1e-10, 1e-6), scale="log"
        ),
        "g_h": IndependentScalarParameter(
            1e-9, is_sampled=True, range=(1e-12, 1e-7), scale="log"
        ),
        "C_m": IndependentScalarParameter(
            1e-10, is_sampled=True, range=(1e-12, 1e-9), scale="log"
        ),
        "E_leak": IndependentScalarParameter(-0.080),
        "E_h": IndependentScalarParameter(-0.030),
        "g_tot": DerivedScalarParameter("g_leak + g_h"),
    },
    constraints=["g_h < g_leak"],
)

# 100 Mohm, 20 ms, -70 mV: what g_leak=8 nS, g_h=2 nS, C_m=200 pF gives.
names = ["R_in", "tau_m", "V_rest"]
target = np.array([1e8, 0.020, -0.070])
spread = np.array([1e7, 0.002, 0.001])


def scores(ps):
    """Each feature's distance from the recording, in standard deviations."""
    v_rest = (ps["g_leak"] * ps["E_leak"] + ps["g_h"] * ps["E_h"]) / ps["g_tot"]
    features = np.array([1 / ps["g_tot"], ps["C_m"] / ps["g_tot"], v_rest])
    return np.abs(features - target) / spread


# 1. BluePyOpt, started from prior draws that satisfy the constraint.
evaluator = BankEvaluator(bank, scores, names)
start = bank.to_unit(bank.to_array(bank.sample(40, seed=0))).tolist()
opt = IBEADEAPOptimisation(evaluator=evaluator, offspring_size=40, seed=1)
_, hof, _, _ = opt.run(max_ngen=40, parent_population=start)
print("1. BluePyOpt (true values: 8e-9, 2e-9, 2e-10)")
print(hof_to_dataframe(bank, hof, objective_names=names).head(3).T)

# 2. DEAP: the same bank and scores, summed into one loss.
toolbox = base.Toolbox()
register_bank(toolbox, bank)


def total_score(ind):
    ps = individual_to_instance(bank, ind)
    return (float(scores(ps).sum()) if bank.is_feasible(ps) else 1e9,)


toolbox.register("evaluate", total_score)
toolbox.register("select", tools.selTournament, tournsize=3)
random.seed(1)
hof = tools.HallOfFame(3)
algorithms.eaMuPlusLambda(
    toolbox.population(n=64, design="sobol"),
    toolbox,
    mu=64,
    lambda_=64,
    cxpb=0.6,
    mutpb=0.4,
    ngen=40,
    halloffame=hof,
    verbose=False,
)
print("2. DEAP eaMuPlusLambda")
print(hof_to_dataframe(bank, hof, objective_names=["total"]).T)
