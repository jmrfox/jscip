"""Infer a passive neuron's leak conductance and capacitance with sbi.

A current step charges a passive membrane. From the steady-state voltage and
the time constant of one noisy recording, neural posterior estimation (NPE)
gives a distribution over the conductance and capacitance behind it.

Expected output: each true value lies inside its 90% interval, and every
posterior sample satisfies the constraints. Takes about half a minute.

Needs the sbi extra.
"""

import numpy as np

from jscip import DerivedScalarParameter, IndependentScalarParameter, ParameterBank

try:
    import torch
    from sbi.inference import NPE

    from jscip.adapters.sbi import make_simulator, samples_to_dataframe, to_sbi_prior
except ImportError:
    print('This example needs sbi: pip install "jscip[sbi]"')
    raise SystemExit(0) from None

bank = ParameterBank(
    {
        # SI units. Both parameters span two decades, so use a log scale.
        "gL": IndependentScalarParameter(
            1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"
        ),
        "cm": IndependentScalarParameter(
            1e-10, is_sampled=True, range=(1e-11, 1e-9), scale="log"
        ),
        "EL": IndependentScalarParameter(-0.065),  # fixed, in volts
        "I": IndependentScalarParameter(5e-11),  # fixed, in amperes
        "tau": DerivedScalarParameter("cm / gL"),  # seconds
    },
    constraints=["tau > 0.002", "tau < 0.2"],
)

rng = np.random.default_rng(0)


def simulate(ps):
    """Measured deflection and time constant, each with 10% noise, in log10."""
    deflection = ps["I"] / ps["gL"]
    clean = np.log10([deflection, ps["tau"]])
    return clean + rng.normal(scale=np.log10(1.1), size=2)


torch.manual_seed(0)
torch.set_num_threads(1)  # faster for networks this small

# 1. The prior and the simulator share one space: unit-cube coordinates.
prior = to_sbi_prior(bank, space="unit")
simulator = make_simulator(bank, simulate, space="unit")

# 2. Simulate and train.
theta = prior.sample((1500,))
x = simulator(theta)
inference = NPE(prior, show_progress_bars=False)
inference.append_simulations(theta, x).train(
    training_batch_size=100, learning_rate=2e-3, max_num_epochs=25
)
posterior = inference.build_posterior()

# 3. Infer the parameters behind one recording with gL = 10 nS and cm = 200 pF.
truth = bank.get_default_values()
truth["cm"] = 2e-10
truth["tau"] = truth["cm"] / truth["gL"]
samples = posterior.sample(
    (2000,), x=torch.tensor(simulate(truth), dtype=torch.float32)
)

# 4. Back to full parameter sets, in SI units, with tau computed.
df = samples_to_dataframe(bank, samples, space="unit")
print(f"\n{'':4} {'true':>9} {'median':>9}   90% interval")
for name in ("gL", "cm", "tau"):
    low, mid, high = df[name].quantile([0.05, 0.5, 0.95])
    print(f"{name:4} {truth[name]:9.2e} {mid:9.2e}   {low:.2e} to {high:.2e}")
print("All samples satisfy the constraints:", bool(bank.is_feasible(df).all()))
