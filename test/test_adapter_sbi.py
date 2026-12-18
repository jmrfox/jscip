"""Tests for jscip.adapters.sbi, on passive-membrane banks in SI units."""

import importlib
import math
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

torch = pytest.importorskip("torch")
pytest.importorskip("sbi")

from sbi.inference import NPE, simulate_for_sbi  # noqa: E402
from sbi.inference.posteriors import VIPosterior  # noqa: E402
from sbi.inference.potentials.base_potential import (  # noqa: E402
    CustomPotentialWrapper,
)
from sbi.utils import process_prior  # noqa: E402
from sbi.utils.sbiutils import mcmc_transform, within_support  # noqa: E402

from jscip import (  # noqa: E402
    DerivedScalarParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
    ParameterSet,
)
from jscip.adapters.sbi import (  # noqa: E402
    make_simulator,
    samples_to_dataframe,
    to_sbi_prior,
)

LN_100 = math.log(100.0)


@pytest.fixture
def one_thread():
    """Networks this small train several times faster without threading."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def membrane_bank(constraints=None, **kwargs):
    """Leak conductance (S), capacitance (F) and leak reversal (V)."""
    return ParameterBank(
        {
            "gL": IndependentScalarParameter(
                1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"
            ),
            "cm": IndependentScalarParameter(
                1e-10, is_sampled=True, range=(1e-11, 1e-9), scale="log"
            ),
            "EL": IndependentScalarParameter(
                -0.065, is_sampled=True, range=(-0.08, -0.05)
            ),
            "I": IndependentScalarParameter(1e-11),
            "tau": DerivedScalarParameter("cm / gL"),
        },
        constraints=constraints,
        **kwargs,
    )


def int_bank():
    return ParameterBank(
        {"n_seg": IndependentScalarParameter(2, is_sampled=True, range=(1, 4))}
    )


# ---------------------------------------------------------------- the prior


@pytest.mark.parametrize("space", ["raw", "unit"])
@pytest.mark.parametrize("array_mode", [False, True])
def test_sample_and_log_prob_shapes(space, array_mode):
    prior = to_sbi_prior(membrane_bank(array_mode=array_mode), space=space)
    assert prior.sample().shape == (3,)
    assert prior.log_prob(prior.sample()).shape == ()
    theta = prior.sample((4, 5))
    assert theta.shape == (4, 5, 3)
    assert theta.dtype == torch.float32
    assert prior.log_prob(theta).shape == (4, 5)
    assert prior.sample((0,)).shape == (0, 3)


def test_raw_log_prob_is_the_prior_density():
    prior = to_sbi_prior(membrane_bank())
    theta = torch.tensor([[1e-8, 1e-10, -0.065]])
    # Two log-uniforms over two decades, and a uniform 0.03 V wide.
    expected = (
        -math.log(1e-8)
        - math.log(LN_100)
        - math.log(1e-10)
        - math.log(LN_100)
        - math.log(0.03)
    )
    assert prior.log_prob(theta).item() == pytest.approx(expected, rel=1e-6)


def test_unit_log_prob_is_flat_for_flat_priors():
    """Log-uniform and uniform priors are both uniform on the unit cube."""
    prior = to_sbi_prior(membrane_bank(), space="unit")
    lp = prior.log_prob(prior.sample((50,)))
    np.testing.assert_allclose(lp.numpy(), 0.0, atol=1e-5)


def test_loguniform_distribution_gets_a_log_unit_space():
    """scale="log" is implied, and the log map is applied once."""
    bank = ParameterBank(
        {
            "gL": IndependentScalarParameter(
                1e-8,
                is_sampled=True,
                distribution={"kind": "loguniform", "low": 1e-9, "high": 1e-7},
            )
        }
    )
    prior = to_sbi_prior(bank, space="unit")
    u = torch.tensor([[0.0], [0.25], [0.5], [1.0]])
    np.testing.assert_allclose(prior.log_prob(u).numpy(), 0.0, atol=1e-5)
    gl = samples_to_dataframe(bank, u, space="unit")["gL"]
    np.testing.assert_allclose(gl, [1e-9, 10**-8.5, 1e-8, 1e-7], rtol=1e-5)
    assert prior.sample((2000,)).mean().item() == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize(
    "param",
    [
        IndependentScalarParameter(
            -0.065,
            is_sampled=True,
            range=(-0.08, -0.05),
            distribution={"kind": "normal", "loc": -0.07, "scale": 0.005},
        ),
        IndependentScalarParameter(
            1e-8,
            is_sampled=True,
            range=(1e-9, 1e-7),
            scale="log",
            distribution={"kind": "lognormal", "s": 1.0, "scale": 1e-8},
        ),
    ],
)
def test_unit_log_prob_integrates_to_one(param):
    prior = to_sbi_prior(ParameterBank({"p": param}), space="unit", dtype=torch.float64)
    n = 20_000
    u = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    density = prior.log_prob(u[:, None]).exp()
    assert density.mean().item() == pytest.approx(1.0, abs=1e-4)
    assert density.std() > 0.1  # not flat, so the Jacobian is really tested


@pytest.mark.parametrize("space", ["raw", "unit"])
def test_out_of_bounds_is_minus_inf(space):
    prior = to_sbi_prior(membrane_bank(), space=space)
    outside = torch.tensor([[2.0, 0.5, 0.5], [-0.1, 0.5, 0.5], [0.5, 0.5, 1.01]])
    assert torch.isneginf(prior.log_prob(outside)).all()
    assert not prior.support.check(outside).any()


def test_nan_is_outside():
    prior = to_sbi_prior(membrane_bank(), space="unit")
    theta = torch.tensor([[float("nan"), 0.5, 0.5]])
    assert torch.isneginf(prior.log_prob(theta)).all()


@pytest.mark.parametrize("space", ["raw", "unit"])
def test_constraints(space):
    bank = membrane_bank(constraints=["tau > 0.01"])
    prior = to_sbi_prior(bank, space=space)
    theta = prior.sample((500,))
    assert torch.isfinite(prior.log_prob(theta)).all()
    assert prior.support.check(theta).all()

    # tau = 1e-11 / 1e-8 = 1 ms: inside the box, but infeasible.
    bad = np.array([[1e-8, 1e-11, -0.065]])
    if space == "unit":
        bad = membrane_bank().to_unit(bad)
    bad = torch.as_tensor(bad, dtype=torch.float32)
    assert torch.isneginf(prior.log_prob(bad)).all()
    # sbi drops posterior samples by the support, so it must see constraints.
    assert not within_support(prior, bad).any()


def test_constrained_density_is_not_renormalized():
    free = to_sbi_prior(membrane_bank())
    constrained = to_sbi_prior(membrane_bank(constraints=["tau > 0.01"]))
    theta = constrained.sample((20,))
    torch.testing.assert_close(constrained.log_prob(theta), free.log_prob(theta))


# 0.1 rounds up in float32, 0.7 and 1e-9 round to a different value too.
@pytest.mark.parametrize("low,high", [(0.1, 0.1 + 1e-7), (0.3, 0.7), (1e-9, 3e-9)])
def test_float32_samples_stay_inside_the_float64_range(low, high):
    bank = ParameterBank(
        {"g": IndependentScalarParameter(low, is_sampled=True, range=(low, high))}
    )
    prior = to_sbi_prior(bank)
    theta = prior.sample((2000,))
    assert theta.dtype == torch.float32
    # The bank itself, in float64, accepts every sample.
    assert np.isfinite(bank.log_prob(theta.double().numpy())).all()


def test_bounds_rounded_by_someone_else_are_accepted():
    """sbi and users round to nearest, which can land just outside."""
    for low, high in [(0.1, 0.7), (0.3, 0.9), (1e-9, 1e-7), (3e-9, 7e-9)]:
        bank = ParameterBank(
            {"g": IndependentScalarParameter(low, is_sampled=True, range=(low, high))}
        )
        edges = torch.tensor([[low], [high]], dtype=torch.float32)
        assert torch.isfinite(to_sbi_prior(bank).log_prob(edges)).all()
        assert torch.isfinite(to_sbi_prior(bank).log_prob(edges.double())).all()


def test_torch_manual_seed_reproduces_samples():
    prior = to_sbi_prior(membrane_bank())
    torch.manual_seed(3)
    a, b = prior.sample((5,)), prior.sample((5,))
    torch.manual_seed(3)
    assert torch.equal(a, prior.sample((5,)))
    assert not torch.equal(a, b)


def test_prior_is_a_snapshot_of_the_bank():
    bank = membrane_bank()
    prior = to_sbi_prior(bank)
    bank.add_constraint("tau > 1e9")
    assert prior.sample((3,)).shape == (3, 3)


def test_int_parameters_use_the_nearest_whole_number():
    prior = to_sbi_prior(int_bank())
    assert set(prior.sample((200,)).flatten().tolist()) == {1.0, 2.0, 3.0, 4.0}
    lp = prior.log_prob(torch.tensor([[2.0], [2.3], [4.4], [4.6], [0.4]]))
    assert lp[:3].tolist() == pytest.approx([-math.log(4)] * 3)
    assert torch.isneginf(lp[3:]).all()


@pytest.mark.parametrize("space", ["raw", "unit"])
@pytest.mark.parametrize(
    "param,masses",
    [
        (
            IndependentScalarParameter(2, is_sampled=True, range=(1, 3)),
            {1: 1 / 3, 2: 1 / 3, 3: 1 / 3},
        ),
        (
            IndependentScalarParameter(
                True, is_sampled=True, distribution={"kind": "bernoulli", "p": 0.3}
            ),
            {0: 0.7, 1: 0.3},
        ),
        (
            IndependentScalarParameter(
                1,
                is_sampled=True,
                range=(0, 2),
                distribution={"kind": "binomial", "n": 2, "p": 0.5},
            ),
            {0: 0.25, 1: 0.5, 2: 0.25},
        ),
    ],
    ids=["int", "bool", "binomial"],
)
def test_whole_numbers_keep_their_probability(space, param, masses):
    """Continuous samplers such as MCMC must give each value its prior mass."""
    bank = ParameterBank({"n": param})
    prior = to_sbi_prior(bank, space=space, dtype=torch.float64)
    n = 60_000
    z = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    low, high = (-1.0, 5.0) if space == "raw" else (0.0, 1.0)
    theta = (low + z * (high - low))[:, None]
    weight = prior.log_prob(theta).exp() * (high - low) / n
    assert weight.sum().item() == pytest.approx(1.0, abs=1e-3)

    inside = weight > 0
    values = samples_to_dataframe(bank, theta[inside], space=space)["n"]
    for value, mass in masses.items():
        picked = torch.as_tensor((values == value).to_numpy(copy=True))
        got = weight[inside][picked].sum().item()
        assert got == pytest.approx(mass, abs=1e-3)
    assert prior.support.check(theta[inside]).all()


@pytest.mark.parametrize("space", ["raw", "unit"])
def test_prior_samples_of_ints_survive_the_round_trip(space):
    prior = to_sbi_prior(int_bank(), space=space)
    torch.manual_seed(0)
    df = samples_to_dataframe(int_bank(), prior.sample((4000,)), space=space)
    counts = df["n_seg"].value_counts(normalize=True)
    assert sorted(counts.index) == [1, 2, 3, 4]
    np.testing.assert_allclose(counts, 0.25, atol=0.03)


def test_vector_parameters():
    bank = ParameterBank(
        {
            "g": IndependentVectorParameter(
                [1e-8, 1e-8],
                is_sampled=True,
                range=([1e-9, 1e-9], [1e-7, 1e-7]),
                scale="log",
            )
        }
    )
    prior = to_sbi_prior(bank, space="unit")
    theta = prior.sample((10,))
    assert theta.shape == (10, 2)
    np.testing.assert_allclose(prior.log_prob(theta).numpy(), 0.0, atol=1e-5)


def test_bad_arguments():
    with pytest.raises(ValueError, match="space"):
        to_sbi_prior(membrane_bank(), space="log")
    with pytest.raises(ValueError, match="sampled"):
        to_sbi_prior(ParameterBank({"a": IndependentScalarParameter(1.0)}))
    with pytest.raises(ValueError, match="dtype"):
        to_sbi_prior(membrane_bank(), dtype=torch.int64)
    unbounded = ParameterBank(
        {
            "EL": IndependentScalarParameter(
                0.0,
                is_sampled=True,
                distribution={"kind": "normal", "loc": 0.0, "scale": 1.0},
            )
        }
    )
    with pytest.raises(ValueError, match="finite bounds"):
        to_sbi_prior(unbounded, space="unit")
    with pytest.raises(ValueError, match="width"):
        to_sbi_prior(membrane_bank()).log_prob(torch.zeros(2, 5))


# ------------------------------------------------------------- the gradient


def sampled(value, distribution=None, **kwargs):
    return IndependentScalarParameter(
        value, is_sampled=True, distribution=distribution, **kwargs
    )


GRADIENT_PARAMS = {
    "uniform": sampled(0.5, range=(0.1, 0.9)),
    "log": sampled(1e-8, range=(1e-9, 1e-7), scale="log"),
    "normal": sampled(
        -0.065, {"kind": "normal", "loc": -0.07, "scale": 0.005}, range=(-0.08, -0.05)
    ),
    "lognormal": sampled(
        1e-8, {"kind": "lognormal", "s": 0.7, "scale": 2e-8}, range=(1e-9, 1e-7)
    ),
    "lognormal-log": sampled(
        1e-8,
        {"kind": "lognormal", "s": 0.7, "scale": 2e-8},
        range=(1e-9, 1e-7),
        scale="log",
    ),
    "gamma": sampled(2.0, {"kind": "gamma", "a": 2.5, "scale": 0.7}, range=(0.1, 5)),
    "beta": sampled(0.4, {"kind": "beta", "a": 2.0, "b": 3.0}, range=(0.05, 0.95)),
    "expon": sampled(1.0, {"kind": "expon", "scale": 0.5}, range=(0.1, 3.0)),
    "frozen-norm": sampled(0.5, stats.norm(0.4, 0.2), range=(0.0, 1.0)),
    "shifted-gamma": sampled(2.0, stats.gamma(2.0, loc=0.5, scale=0.3), range=(1, 3)),
    "mvnormal": IndependentVectorParameter(
        [0.0, 0.0],
        is_sampled=True,
        distribution="mvnormal",
        mean=[0.1, -0.2],
        cov=[[1.0, 0.6], [0.6, 2.0]],
        range=([-3, -3], [3, 3]),
    ),
    "log-vector": IndependentVectorParameter(
        [1e-8, 1e-8],
        is_sampled=True,
        range=([1e-9, 1e-9], [1e-7, 1e-7]),
        scale="log",
    ),
}


@pytest.mark.parametrize("space", ["raw", "unit"])
@pytest.mark.parametrize("name", GRADIENT_PARAMS)
def test_gradient_matches_finite_differences(name, space):
    bank = ParameterBank({"p": GRADIENT_PARAMS[name]})
    prior = to_sbi_prior(bank, space=space, dtype=torch.float64)
    low, high = np.zeros(bank.dim), np.ones(bank.dim)
    if space == "raw":
        low, high = bank.lower_bounds, bank.upper_bounds
    low, high = torch.as_tensor(low), torch.as_tensor(high)
    z = torch.linspace(0.1, 0.9, 7, dtype=torch.float64)
    z = torch.stack([z, z.flip(0)], dim=1)[:, : bank.dim]
    theta = (low + z * (high - low)).requires_grad_()
    (grad,) = torch.autograd.grad(prior.log_prob(theta).sum(), theta)

    for j in range(bank.dim):
        step = torch.zeros_like(theta)
        step[:, j] = 1e-5 * (high - low)[j]
        with torch.no_grad():
            diff = prior.log_prob(theta + step) - prior.log_prob(theta - step)
        expected = diff / (2 * step[:, j])
        scale = 1 / (high - low)[j].item()
        torch.testing.assert_close(grad[:, j], expected, rtol=1e-4, atol=1e-4 * scale)


def test_gradient_does_not_change_the_value():
    prior = to_sbi_prior(membrane_bank(constraints=["tau > 0.01"]))
    theta = prior.sample((50,))
    with_grad = prior.log_prob(theta.clone().requires_grad_())
    assert with_grad.requires_grad
    assert torch.equal(with_grad.detach(), prior.log_prob(theta))


def test_gradient_is_zero_outside_the_support():
    prior = to_sbi_prior(membrane_bank(constraints=["tau > 0.01"]))
    theta = torch.tensor(
        [[1e-8, 1e-9, -0.065], [1e-8, 1e-11, -0.065], [-1.0, 1e-9, -0.065]],
        requires_grad=True,
    )
    lp = prior.log_prob(theta)
    assert torch.isfinite(lp).tolist() == [True, False, False]
    (grad,) = torch.autograd.grad(lp.sum(), theta)
    assert torch.isfinite(grad).all()
    assert grad[0, 0] != 0
    assert (grad[1:] == 0).all()


def test_int_dimensions_have_no_gradient():
    theta = torch.tensor([[2.2]], requires_grad=True)
    (grad,) = torch.autograd.grad(to_sbi_prior(int_bank()).log_prob(theta).sum(), theta)
    assert grad.item() == 0


def test_unsupported_distribution_refuses_a_gradient():
    """Silence here would let variational inference ignore the prior."""
    bank = ParameterBank({"g": sampled(0.5, stats.t(4), range=(-2.0, 2.0))})
    prior = to_sbi_prior(bank)
    theta = prior.sample((5,)).requires_grad_()
    with pytest.raises(NotImplementedError, match="'g'.*gradient"):
        prior.log_prob(theta)
    with torch.no_grad():
        assert torch.isfinite(prior.log_prob(theta)).all()
    assert torch.isfinite(prior.log_prob(theta.detach())).all()
    # sbi calls this on tensors that require grad, for example in map().
    assert prior.support.check(theta).all()


@pytest.mark.slow
@pytest.mark.usefixtures("one_thread")
def test_variational_inference_uses_the_prior():
    """A narrow normal prior and a weak likelihood, with a known posterior."""
    bank = ParameterBank(
        {
            name: sampled(
                0.5, {"kind": "normal", "loc": 0.5, "scale": 0.05}, range=(0.0, 1.0)
            )
            for name in ("a", "b")
        }
    )
    prior = to_sbi_prior(bank)
    x_o = torch.zeros(1, 1)

    def fit(log_prior):
        def potential(theta, x_o):
            likelihood = torch.distributions.Normal(0.8, 0.2).log_prob(theta).sum(-1)
            return likelihood + log_prior(theta)

        torch.manual_seed(0)
        posterior = VIPosterior(
            CustomPotentialWrapper(potential, prior, x_o),
            prior,
            theta_transform=mcmc_transform(prior),
            q="gaussian",
        ).set_default_x(x_o)
        posterior.train(
            max_num_iters=400,
            learning_rate=0.03,
            n_particles=128,
            show_progress_bar=False,
            quality_control=False,
        )
        return posterior.sample((4000,))

    samples = fit(prior.log_prob)
    # Exact mean 0.518. Without the prior's gradient it comes out near 0.74.
    np.testing.assert_allclose(samples.mean(0), 0.518, atol=0.015)
    # The same fit with the prior written in torch. Its spread depends on how far
    # this sbi version's optimizer gets, so compare the two fits.
    torch_prior = torch.distributions.Normal(0.5, 0.05)
    reference = fit(lambda theta: torch_prior.log_prob(theta).sum(-1))
    torch.testing.assert_close(samples, reference, rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------- inside sbi


@pytest.mark.parametrize("space", ["raw", "unit"])
def test_process_prior_accepts_it_unchanged(space):
    prior = to_sbi_prior(membrane_bank(constraints=["tau > 0.01"]), space=space)
    processed, n_params, returns_numpy = process_prior(prior)
    assert processed is prior
    assert (n_params, returns_numpy) == (3, False)


@pytest.mark.filterwarnings("ignore:Prior has dtype")
def test_process_prior_float64():
    """sbi casts a float64 prior's samples to float32; they stay valid."""
    bank = ParameterBank(
        {"g": IndependentScalarParameter(0.1, is_sampled=True, range=(0.1, 0.1 + 1e-7))}
    )
    processed, _, _ = process_prior(to_sbi_prior(bank, dtype=torch.float64))
    theta = processed.sample((1000,))
    assert theta.dtype == torch.float32
    assert torch.isfinite(processed.log_prob(theta)).all()


def normal(loc, scale, **kwargs):
    return IndependentScalarParameter(
        loc,
        is_sampled=True,
        distribution={"kind": "normal", "loc": loc, "scale": scale},
        **kwargs,
    )


@pytest.mark.parametrize(
    "bank",
    [
        membrane_bank(),
        ParameterBank({"a": normal(0.0, 1.0), "b": normal(5.0, 2.0)}),
        ParameterBank({"a": normal(0.0, 1.0), "b": normal(0.0, 1.0, range=(0, 2))}),
    ],
    ids=["bounded", "unbounded", "mixed"],
)
@pytest.mark.filterwarnings("ignore:The passed discrete prior")
def test_mcmc_transform_round_trips(bank):
    """sbi's MCMC samples in an unconstrained space built from the support."""
    prior = to_sbi_prior(bank, dtype=torch.float32)
    transform = mcmc_transform(prior)
    theta = prior.sample((100,))
    z = transform(theta)
    assert torch.isfinite(z).all()
    torch.testing.assert_close(transform.inv(z), theta, rtol=1e-2, atol=1e-5)
    assert transform.log_abs_det_jacobian(theta, z).shape == (100,)


def test_prior_pickles():
    prior = to_sbi_prior(membrane_bank(constraints=["tau > 0.01"]), space="unit")
    again = pickle.loads(pickle.dumps(prior))
    theta = prior.sample((5,))
    torch.testing.assert_close(again.log_prob(theta), prior.log_prob(theta))


def test_to_cpu_returns_the_prior():
    prior = to_sbi_prior(membrane_bank())
    assert prior.to("cpu") is prior
    assert prior.sample((2,)).device.type == "cpu"


# ------------------------------------------------- simulator and posterior


def tau_and_rin(p):
    """Membrane time constant (s) and input resistance (ohm)."""
    return [p["tau"], 1 / p["gL"]]


THETA = [[1e-8, 1e-10, -0.065], [2e-9, 1e-10, -0.07]]
EXPECTED_X = [[0.01, 1e8], [0.05, 5e8]]


def as_space(rows, space):
    rows = np.array(rows)
    if space == "unit":
        rows = membrane_bank().to_unit(rows)
    return torch.as_tensor(rows, dtype=torch.float32)


@pytest.mark.parametrize("space", ["raw", "unit"])
def test_simulator_gets_full_parameter_sets(space):
    seen = []

    def fn(ps):
        seen.append(ps)
        return tau_and_rin(ps)

    simulator = make_simulator(membrane_bank(), fn, space=space)
    x = simulator(as_space(THETA, space))
    assert x.dtype == torch.float32
    np.testing.assert_allclose(x.numpy(), EXPECTED_X, rtol=1e-5)
    assert isinstance(seen[0], ParameterSet)
    assert list(seen[0].index) == ["gL", "cm", "EL", "I", "tau"]
    assert seen[0]["I"] == 1e-11  # fixed parameters are filled in


def test_batched_simulator_gets_one_dataframe():
    calls = []

    def fn(df):
        calls.append(df)
        return np.column_stack([df["tau"], 1 / df["gL"]])

    simulator = make_simulator(membrane_bank(), fn, batched=True)
    x = simulator(as_space(THETA, "raw"))
    np.testing.assert_allclose(x.numpy(), EXPECTED_X, rtol=1e-5)
    assert len(calls) == 1 and isinstance(calls[0], pd.DataFrame)


@pytest.mark.parametrize("batched", [False, True])
def test_simulator_output_shapes(batched):
    """One number per set gives a column; one theta gives an unbatched x."""
    scalar = make_simulator(membrane_bank(), lambda p: p["tau"], batched=batched)
    theta = as_space(THETA, "raw")
    assert scalar(theta).shape == (2, 1)
    assert scalar(theta[0]).shape == (1,)
    assert scalar(theta.numpy()).shape == (2, 1)


def test_batched_simulator_must_return_one_row_per_set():
    simulator = make_simulator(membrane_bank(), lambda df: np.zeros(5), batched=True)
    with pytest.raises(ValueError, match="5 outputs for 2 parameter sets"):
        simulator(as_space(THETA, "raw"))


def test_simulator_works_in_simulate_for_sbi():
    bank = membrane_bank(constraints=["tau > 0.01"])
    simulator = make_simulator(bank, tau_and_rin, space="unit")
    theta, x = simulate_for_sbi(
        simulator, to_sbi_prior(bank, space="unit"), 20, show_progress_bar=False
    )
    assert theta.shape == (20, 3) and x.shape == (20, 2)
    assert (x[:, 0] > 0.0099).all()


@pytest.mark.parametrize("space", ["raw", "unit"])
def test_samples_to_dataframe(space):
    df = samples_to_dataframe(membrane_bank(), as_space(THETA, space), space=space)
    assert list(df.columns) == ["gL", "cm", "EL", "I", "tau"]
    np.testing.assert_allclose(df["gL"], [1e-8, 2e-9], rtol=1e-5)
    np.testing.assert_allclose(df["tau"], [0.01, 0.05], rtol=1e-5)


def test_simulator_is_a_snapshot_of_the_bank():
    """Like the prior, so that the two cannot drift apart."""
    bank = membrane_bank()
    simulator = make_simulator(bank, lambda ps: ps["I"])
    bank["I"].value = 1.0
    assert simulator(as_space(THETA, "raw"))[0].item() == pytest.approx(1e-11)


@pytest.mark.parametrize("batched", [False, True])
def test_simulator_rejects_an_empty_batch(batched):
    """The output width is unknown until a simulation has run."""
    simulator = make_simulator(membrane_bank(), tau_and_rin, batched=batched)
    with pytest.raises(ValueError, match="no parameter sets"):
        simulator(torch.zeros(0, 3))


def test_samples_to_dataframe_rounds_ints():
    df = samples_to_dataframe(int_bank(), torch.tensor([[1.2], [3.9]]))
    assert df["n_seg"].tolist() == [1, 4]
    assert np.issubdtype(df["n_seg"].dtype, np.integer)


def test_theta_from_the_wrong_space_is_rejected():
    """Unit coordinates read as raw values would silently be nonsense."""
    unit_theta = as_space(THETA, "unit")
    with pytest.raises(ValueError, match="gL.*space='raw'"):
        samples_to_dataframe(membrane_bank(), unit_theta)
    with pytest.raises(ValueError, match="gL.*space='raw'"):
        make_simulator(membrane_bank(), tau_and_rin)(unit_theta)


# ---------------------------------------------------------------- end to end


@pytest.mark.slow
@pytest.mark.usefixtures("one_thread")
@pytest.mark.filterwarnings("ignore:Maximum number of epochs")
def test_npe_recovers_a_passive_membrane(tmp_path, monkeypatch):
    """Infer gL and cm from a noisy time constant and input resistance."""
    monkeypatch.chdir(tmp_path)  # sbi writes training logs to ./sbi-logs
    noise = 0.05  # standard deviation, in decades
    bank = ParameterBank(
        {
            "gL": IndependentScalarParameter(
                1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"
            ),
            "cm": IndependentScalarParameter(
                1e-10, is_sampled=True, range=(1e-11, 1e-9), scale="log"
            ),
            "tau": DerivedScalarParameter("cm / gL"),
        },
        constraints=["tau > 0.01"],
    )

    def simulate(df):
        clean = np.column_stack([np.log10(df["tau"]), -np.log10(df["gL"])])
        return clean + noise * torch.randn(clean.shape).numpy()

    torch.manual_seed(0)
    prior, _, _ = process_prior(to_sbi_prior(bank, space="unit"))
    simulator = make_simulator(bank, simulate, space="unit", batched=True)
    theta = prior.sample((2000,))
    inference = NPE(prior, show_progress_bars=False)
    inference.append_simulations(theta, simulator(theta)).train(
        training_batch_size=100, learning_rate=2e-3, max_num_epochs=30
    )
    posterior = inference.build_posterior()

    # tau = 12.6 ms sits close to the 10 ms constraint: gL = 10**-8, R = 1e8.
    x_o = torch.tensor([[-1.9, 8.0]])
    samples = posterior.sample((1000,), x=x_o, show_progress_bars=False)
    df = samples_to_dataframe(bank, samples, space="unit")

    assert (df["tau"] > 0.01).all()
    log_gl = np.log10(df["gL"])
    log_cm = np.log10(df["cm"])
    # log gL = -R and log cm = tau - R, so their spreads are 1 and sqrt(2) noise.
    assert log_gl.mean() == pytest.approx(-8.0, abs=0.03)
    assert log_cm.mean() == pytest.approx(-9.9, abs=0.04)
    assert log_gl.std() == pytest.approx(noise, rel=0.4)
    assert log_cm.std() == pytest.approx(noise * math.sqrt(2), rel=0.4)


# ------------------------------------------------------------ optional import


def test_jscip_does_not_import_torch():
    code = "import sys, jscip; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_missing_torch_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.delitem(sys.modules, "jscip.adapters.sbi")
    with pytest.raises(
        ImportError,
        match=r"pip install \"jscip\[sbi\] @ git\+https://github.com/jmrfox/jscip.git\"",
    ):
        importlib.import_module("jscip.adapters.sbi")
