"""Build a cell's bank from smaller banks, one per mechanism.

Shows merge() and what it does when both banks define the same parameter.

Expected output: an error for the shared name, then the value that each
on_collision setting keeps.
"""

from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank

passive = ParameterBank(
    {
        "g_L": IndependentScalarParameter(3e-4, is_sampled=True, range=(1e-4, 1e-3)),
        "temp_C": IndependentScalarParameter(6.3),
    }
)
sodium = ParameterBank(
    {
        "g_Na": IndependentScalarParameter(0.12, is_sampled=True, range=(0.05, 0.3)),
        "temp_C": IndependentScalarParameter(34.0),
    },
    constraints=["g_Na > 0.06"],
)

print("1. Both banks define temp_C:")
try:
    passive.copy().merge(sodium)
except KeyError as e:
    print("  ", e.args[0])

print("\n2. Choose which one wins:")
for mode in ("underwrite", "overwrite"):
    cell = passive.copy()
    cell.merge(sodium, on_collision=mode)
    print(f"   {mode}: temp_C = {cell.get_value('temp_C')}")

print("\n3. Constraints come along, and the result is an ordinary bank:")
cell.add_parameter("ratio", DerivedScalarParameter("g_Na / g_L"))
print("   parameters:", cell.names)
print("   constraints:", cell.constraints)
