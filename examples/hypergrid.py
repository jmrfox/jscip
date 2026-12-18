"""Sweep a neuron's firing rate over a grid of parameters.

Gives each parameter its own grid, linear or logarithmic, and runs a leaky
integrate-and-fire model at every grid point.

Expected output: the 12 grid points as a table of firing rates, which grow
with the current and shrink with the leak conductance.
"""

from neuron_models import lif_rate

from jscip import IndependentScalarParameter, ParameterBank

bank = ParameterBank(
    {
        "g_L": IndependentScalarParameter(  # S; log scale: 5, 10 and 20 nS
            1e-8, is_sampled=True, range=(5e-9, 2e-8), scale="log", grid_points=3
        ),
        "current": IndependentScalarParameter(  # A; explicit points
            2e-10,
            is_sampled=True,
            range=(0.0, 1e-9),
            grid_points=[1e-10, 2e-10, 4e-10, 8e-10],
        ),
        "C_m": IndependentScalarParameter(2e-10),
        "E_L": IndependentScalarParameter(-0.070),
        "V_th": IndependentScalarParameter(-0.050),
        "t_ref": IndependentScalarParameter(0.002),
    }
)

# design() returns a DataFrame and drops points that break a constraint.
# n is the number of points for parameters without their own grid_points.
grid = bank.design(3, method="grid")
grid["rate_Hz"] = lif_rate(**grid)
print("1. Firing rate (Hz):")
print(grid.pivot(index="g_L", columns="current", values="rate_Hz").round(1))

# compute_hypergrid() gives the same points as a list of ParameterSets.
points = bank.compute_hypergrid()
print(f"\n2. {len(points)} ParameterSets; the first has g_L = {points[0]['g_L']:.1e} S")
