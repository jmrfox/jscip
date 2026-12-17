"""Save a bank to JSON or YAML and load it back.

Expression strings are saved; Python functions are not, so add those again
after loading.

Expected output: the loaded bank draws the same samples, and the skipped
function is listed as missing until it is added back.
"""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank

bank = ParameterBank(
    {
        "g_L": IndependentScalarParameter(
            1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"
        ),
        "C_m": IndependentScalarParameter(2e-10),
        "tau_m": DerivedScalarParameter("C_m / g_L"),
    },
    constraints=["tau_m < 0.05"],
)

with TemporaryDirectory() as folder:
    path = Path(folder) / "cell.json"
    bank.to_json(path)
    loaded = ParameterBank.from_json(path)
print(
    "1. Same samples after loading:",
    loaded.sample(5, seed=0).equals(bank.sample(5, seed=0)),
)


def slow_cell(ps):
    return ps["tau_m"] > 0.02


bank.add_parameter("is_slow", DerivedScalarParameter(slow_cell))
try:
    bank.to_json()
except ValueError as e:
    print("2. Functions cannot be saved:", str(e).split(":")[0])

logging.disable(logging.WARNING)  # to_json also logs what it leaves out
loaded = ParameterBank.from_json(bank.to_json(callables="skip"))
print("3. With callables='skip':", loaded.names)
loaded.add_parameter("is_slow", DerivedScalarParameter(slow_cell))
print("   after adding it again:", loaded.names)
