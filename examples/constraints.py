"""Keep only the parameter sets that make sense.

Shows the three ways to write a constraint, how to check one parameter set,
and the error you get when almost nothing passes.

Expected output: every sample satisfies the constraints, the bad cell is
infeasible with log_prob -inf, and the impossible bank raises an error.
"""

from jscip import (
    Constraint,
    ConstraintSamplingError,
    DerivedScalarParameter,
    IndependentScalarParameter,
    ParameterBank,
)


def spikes_are_possible(ps):
    """A plain function gets one ParameterSet and returns a bool."""
    return bool(ps["g_Na"] > 2 * ps["g_K"])


def leak_is_small(df):
    """A vectorized function gets a DataFrame and returns one bool per row."""
    return df["g_L"] < 0.05 * df["g_K"]


bank = ParameterBank(
    {
        # S/cm2, as in NEURON's hh mechanism
        "g_Na": IndependentScalarParameter(
            0.12, is_sampled=True, range=(0.01, 1.0), scale="log"
        ),
        "g_K": IndependentScalarParameter(
            0.036, is_sampled=True, range=(0.001, 0.1), scale="log"
        ),
        "g_L": IndependentScalarParameter(
            3e-4, is_sampled=True, range=(1e-5, 1e-2), scale="log"
        ),
        "tau_ms": DerivedScalarParameter("1e-3 / g_L"),  # for 1 uF/cm2
    },
    constraints=[
        "tau_ms > 1 and tau_ms < 50",  # an expression: fast, and can be saved
        spikes_are_possible,
        Constraint(leak_is_small, vectorized=True),
    ],
)

df = bank.sample(1000, seed=0)
print("1. Sampled", len(df), "sets; all feasible:", bool(bank.is_feasible(df).all()))

print("\n2. Check one set, constraint by constraint:")
bad = bank.get_default_values()
bad["g_Na"] = 0.05
print("   each constraint:", bank.evaluate_constraints(bad))
print("   feasible:", bank.is_feasible(bad), " log_prob:", bank.log_prob(bad))

print("\n3. A constraint that is never met raises an error:")
bank.add_constraint("g_Na < 0.01")
try:
    bank.sample(10, seed=0)
except ConstraintSamplingError as e:
    print(f"   accepted {e.accepted} of {e.drawn} draws")
