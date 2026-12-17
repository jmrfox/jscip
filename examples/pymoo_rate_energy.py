"""Trade off firing-rate error against energy cost with NSGA-II.

A leaky integrate-and-fire neuron should fire at 40 Hz while spending as
little power as possible. Both goals cannot be met at once, so instead of one
best fit NSGA-II returns a Pareto front: parameter sets where improving one
goal makes the other worse.

Needs pymoo: pip install jscip[pymoo]
"""

import sys

import numpy as np

from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank

try:
    from jscip.adapters.pymoo import (
        BankProblem,
        IntegerRepair,
        initial_population,
        result_to_dataframe,
    )
except ImportError as e:
    print(f"Skipping this example: {e}")
    sys.exit(0)

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

TARGET_HZ = 40.0

# SI units. Conductance and current span decades, so they use a log scale.
bank = ParameterBank(
    {
        "g_L": IndependentScalarParameter(
            1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"
        ),  # leak conductance, S
        "i_syn": IndependentScalarParameter(
            1e-11, is_sampled=True, range=(1e-12, 1.8e-11), scale="log"
        ),  # mean current per synapse, A
        "n_syn": IndependentScalarParameter(10, is_sampled=True, range=(1, 50)),
        "C_m": IndependentScalarParameter(100e-12),  # F
        "v_th": IndependentScalarParameter(15e-3),  # threshold above rest, V
        "t_ref": IndependentScalarParameter(2e-3),  # s
        "R_in_MOhm": DerivedScalarParameter("1e-6 / g_L"),
    },
    constraints=["R_in_MOhm <= 500"],
)


def objectives(df):
    """Rate error (Hz) and power (pW), one row per candidate neuron."""
    drive = (df["n_syn"] * df["i_syn"]).to_numpy()
    g_l = df["g_L"].to_numpy()
    v_inf = drive / g_l
    rate = np.zeros(len(df))
    on = v_inf > df["v_th"].to_numpy()
    tau = df["C_m"].to_numpy()[on] / g_l[on]
    isi = df["t_ref"][on] - tau * np.log1p(-df["v_th"][on] / v_inf[on])
    rate[on] = 1 / isi
    # 70 mV driving force, plus a 0.5 pW upkeep cost per synapse.
    power_pw = 1e12 * drive * 70e-3 + 0.5 * df["n_syn"].to_numpy()
    return np.column_stack([np.abs(rate - TARGET_HZ), power_pw])


problem = BankProblem(bank, objectives, n_obj=2, vectorized=True)
algorithm = NSGA2(
    pop_size=100,
    sampling=initial_population(problem, 100, seed=1),
    repair=IntegerRepair(),
)
res = minimize(problem, algorithm, ("n_gen", 100), seed=1)

front = result_to_dataframe(bank, res, objective_names=["rate_err_Hz", "power_pW"])
front = front.sort_values("rate_err_Hz")
columns = ["g_L", "i_syn", "n_syn", "R_in_MOhm", "rate_err_Hz", "power_pW"]
print(f"{len(front)} trade-offs; every 12th, from accurate to cheap:")
print(front[columns].iloc[::12].to_string(index=False, float_format="{:.3g}".format))
