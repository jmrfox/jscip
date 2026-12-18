"""Scan a Hodgkin-Huxley patch into a study, crash halfway, and resume.

Each batch of parameter sets is simulated at once and added to the study,
which writes it to disk straight away. The first pass stops after two
batches, as if the machine went down; the second pass runs only what is
missing.

Expected output: the second pass has 12 of 24 sets left, the study ends with
24 rows from 2 runs, and the cells with more sodium conductance fire faster.

Needs the store extra.
"""

import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from neuron_models import hh_rate

from jscip import IndependentScalarParameter, ParameterBank

if importlib.util.find_spec("pyarrow") is None:
    print("Skipped: this example needs the store extra")
    sys.exit()

from jscip.runs import RunRecord, Study

bank = ParameterBank(
    {
        "g_Na": IndependentScalarParameter(  # S/cm2
            0.12, is_sampled=True, range=(0.06, 0.24), scale="log"
        ),
        "g_K": IndependentScalarParameter(  # S/cm2
            0.036, is_sampled=True, range=(0.018, 0.072), scale="log"
        ),
        "g_L": IndependentScalarParameter(3e-4),  # S/cm2
        "E_L": IndependentScalarParameter(-0.0544),  # V
        "C_m": IndependentScalarParameter(1e-6),  # F/cm2
        "I_stim": IndependentScalarParameter(1e-5),  # A/cm2
    }
)
design = bank.sample(24, seed=0)
BATCH = 6


def run(folder, stop_after=None):
    """Simulate every set of the design that the study does not have yet."""
    record = RunRecord.capture(seed=0, bank=bank, tags={"model": "hh_rate"})
    with Study(folder, bank, flush_every=1) as study:
        todo = design[~study.done(design)]
        print(f"{len(todo)} of {len(design)} sets to run")
        for k, start in enumerate(range(0, len(todo), BATCH)):
            if k == stop_after:
                raise KeyboardInterrupt
            batch = todo.iloc[start : start + BATCH]
            rates = hh_rate(*(batch[n] for n in bank.names))
            study.add(batch, [{"rate_Hz": r} for r in rates], record=record)


with TemporaryDirectory() as tmp:
    folder = Path(tmp) / "hh-scan"
    try:
        run(folder, stop_after=2)
    except KeyboardInterrupt:
        print("stopped")
    run(folder)

    study = Study(folder)
    df = study.to_dataframe()
    print(f"{len(df)} rows from {len(study.runs())} runs")
    high_na = df["g_Na"] > df["g_Na"].median()
    print(
        "mean rate (Hz), high g_Na:",
        round(df.loc[high_na, "rate_Hz"].mean()),
        " low g_Na:",
        round(df.loc[~high_na, "rate_Hz"].mean()),
    )
