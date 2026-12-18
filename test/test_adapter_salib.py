"""SALib adapter: problem mapping, designs, pairing checks and known indices."""

import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from jscip import (
    DerivedScalarParameter,
    IndependentScalarParameter,
    IndependentVectorParameter,
    ParameterBank,
)
from jscip.adapters import salib as adapter

pytest.importorskip("SALib")

S = IndependentScalarParameter
# neuron_bank has an int parameter with few values; one test checks the warning.
pytestmark = pytest.mark.filterwarnings("ignore:Morris overstates")
# method -> a small valid design size
METHODS = {"sobol": 16, "morris": 8, "fast": 65, "latin": 64}


def neuron_bank(**kwargs):
    """Conductances in siemens over decades, a truncated normal, an int."""
    return ParameterBank(
        {
            "g_Na": S(1e-7, is_sampled=True, range=(1e-9, 1e-5), scale="log"),
            "C_m": S(1e-11, is_sampled=True, range=(5e-12, 5e-11)),
            "T_ms": S(500.0),
            "E_L": S(
                -60.0,
                is_sampled=True,
                range=(-75.0, -45.0),
                distribution={"kind": "normal", "loc": -60.0, "scale": 5.0},
            ),
            "n_seg": S(5, is_sampled=True, range=(1, 9)),
            "g_dend": IndependentVectorParameter(
                [1e-9, 1e-8], is_sampled=True, range=(1e-10, 1e-6), scale="log"
            ),
            "tau": DerivedScalarParameter("C_m / g_Na"),
        },
        **kwargs,
    )


def ishigami_bank(high=np.pi):
    return ParameterBank(
        {f"x{i}": S(0.0, is_sampled=True, range=(-np.pi, high)) for i in (1, 2, 3)}
    )


def ishigami(df):
    return (
        np.sin(df.x1) + 7 * np.sin(df.x2) ** 2 + 0.1 * df.x3**4 * np.sin(df.x1)
    ).to_numpy()


# ---------------------------------------------------------------- problem


def test_unit_problem_covers_every_sampled_dimension():
    problem = adapter.to_salib_problem(neuron_bank(), space="unit")
    names = ["g_Na", "C_m", "E_L", "n_seg", "g_dend[0]", "g_dend[1]"]
    assert problem["names"] == names
    assert problem["num_vars"] == 6
    assert problem["bounds"] == [[0.0, 1.0]] * 6


@pytest.mark.parametrize(
    ("param", "dist", "bounds"),
    [
        (S(2e-12, is_sampled=True, range=(1e-12, 3e-12)), "unif", [1e-12, 3e-12]),
        (
            S(1e-7, is_sampled=True, range=(1e-9, 1e-5), scale="log"),
            "logunif",
            [1e-9, 1e-5],
        ),
        (
            S(0.0, is_sampled=True, distribution=stats.norm(-60, 5)),
            "norm",
            [-60, 5],
        ),
        (
            S(
                -60.0,
                is_sampled=True,
                range=(-75, -45),
                distribution=stats.norm(-62, 5),
            ),
            "truncnorm",
            [-75, -45, -62, 5],
        ),
        (
            S(-60.0, is_sampled=True, distribution=stats.truncnorm(-2, 3, -60, 5)),
            "truncnorm",
            [-70, -45, -60, 5],
        ),
        (
            S(1e-8, is_sampled=True, distribution=stats.lognorm(0.5, scale=1e-8)),
            "lognorm",
            [np.log(1e-8), 0.5],
        ),
        # scale="log" alone does not make a prior log-uniform.
        (
            S(
                1e-8,
                is_sampled=True,
                scale="log",
                distribution=stats.lognorm(0.5, scale=1e-8),
            ),
            "lognorm",
            [np.log(1e-8), 0.5],
        ),
        (
            S(
                2e-9,
                is_sampled=True,
                scale="log",
                distribution=stats.uniform(1e-9, 9e-9),
            ),
            "unif",
            [1e-9, 1e-8],
        ),
        (
            S(2.0, is_sampled=True, distribution=stats.triang(0.25, loc=1, scale=4)),
            "triang",
            [1, 5, 0.25],
        ),
    ],
)
def test_raw_problem_matches_the_prior(param, dist, bounds):
    from SALib.util import scale_samples

    problem = adapter.to_salib_problem(ParameterBank({"p": param}))
    assert problem["dists"] == [dist]
    np.testing.assert_allclose(problem["bounds"][0], bounds, rtol=1e-12)
    # SALib's own transform of that problem agrees with the jscip prior.
    u = np.linspace(0.01, 0.99, 25)[:, None]
    np.testing.assert_allclose(
        scale_samples(u.copy(), problem)[:, 0], param.ppf(u[:, 0]), rtol=1e-9
    )


@pytest.mark.parametrize(
    "param",
    [
        S(5, is_sampled=True, range=(1, 9)),
        S(1.0, is_sampled=True, distribution=stats.gamma(2.0)),
        # Truncated or shifted versions that SALib cannot express.
        S(1.0, is_sampled=True, range=(0.5, 2), distribution=stats.lognorm(0.5)),
        S(2.0, is_sampled=True, distribution=stats.lognorm(0.5, loc=1)),
        S(2.0, is_sampled=True, distribution=stats.loguniform(1, 10, loc=1)),
        # SALib rejects triangles that end below zero.
        S(-60.0, is_sampled=True, distribution=stats.triang(0.5, -70, 20)),
    ],
)
def test_raw_problem_refuses_priors_salib_lacks(param):
    with pytest.raises(ValueError, match=r"\['p'\].*space=\"unit\""):
        adapter.to_salib_problem(ParameterBank({"p": param}))


def test_problem_input_errors():
    with pytest.raises(ValueError, match="space"):
        adapter.to_salib_problem(neuron_bank(), space="cube")
    with pytest.raises(ValueError, match="no sampled parameters"):
        adapter.to_salib_problem(ParameterBank({"a": S(1.0)}))


def test_mvnormal_vectors_are_refused():
    v = IndependentVectorParameter(
        [0.0, 0.0], is_sampled=True, range=(-1.0, 1.0), distribution="mvnormal"
    )
    with pytest.raises(ValueError, match="mvnormal"):
        adapter.sample(ParameterBank({"v": v}), "sobol", 4)


def test_unit_points_map_through_the_prior():
    bank = neuron_bank()
    df = adapter.from_salib_unit(bank, np.full((1, bank.dim), 0.5))
    assert df.g_Na[0] == pytest.approx(1e-7, rel=1e-9, abs=0)
    assert df.E_L[0] == pytest.approx(-60.0)
    assert df.n_seg[0] == 5
    with pytest.raises(ValueError, match="expected"):
        adapter.from_salib_unit(bank, np.zeros((2, 3)))


# ----------------------------------------------------------------- sample


@pytest.mark.parametrize(
    ("method", "n", "options", "rows"),
    [
        ("sobol", 16, {}, 16 * (6 + 2)),
        ("sobol", 16, {"calc_second_order": True}, 16 * (2 * 6 + 2)),
        ("morris", 8, {}, 8 * (6 + 1)),
        ("fast", 65, {}, 65 * 6),
        ("latin", 64, {}, 64),
    ],
)
def test_sample_returns_full_parameter_sets(method, n, options, rows):
    bank = neuron_bank()
    df = adapter.sample(bank, method, n, seed=0, **options)
    assert len(df) == rows
    assert list(df.columns) == bank.names
    assert np.isfinite(bank.log_prob(df)).all()
    assert df.n_seg.dtype.kind == "i"
    assert (df.T_ms == 500.0).all()
    np.testing.assert_allclose(df.tau, df.C_m / df.g_Na)


def test_log_scale_parameters_are_spread_evenly_per_decade():
    df = adapter.sample(neuron_bank(), "latin", 400, seed=0)
    counts, _ = np.histogram(np.log10(df.g_Na), bins=[-9, -8, -7, -6, -5])
    np.testing.assert_allclose(counts, 100, atol=1)


@pytest.mark.parametrize("method", METHODS)
def test_seed_reproduces_the_design(method):
    bank, n = neuron_bank(), METHODS[method]
    a, b, c = (adapter.sample(bank, method, n, seed=s) for s in (0, 0, 1))
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a.g_Na, c.g_Na, atol=0)


def test_sample_accepts_a_generator_and_ignores_array_mode():
    bank = neuron_bank(array_mode=True)
    rng = np.random.default_rng(0)
    a = adapter.sample(bank, "latin", 8, seed=rng)
    b = adapter.sample(bank, "latin", 8, seed=rng)
    assert isinstance(a, pd.DataFrame)
    assert not np.allclose(a.g_Na, b.g_Na, atol=0)


def test_sample_input_errors():
    bank = neuron_bank()
    with pytest.raises(ValueError, match="method must be one of"):
        adapter.sample(bank, "saltelli", 8)
    for n in (0, 2.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            adapter.sample(bank, "latin", n)


def test_design_points_on_an_infinite_edge_are_refused():
    bank = ParameterBank({"E": S(0.0, is_sampled=True, distribution=stats.norm())})
    # Morris trajectories include quantiles 0 and 1.
    with pytest.raises(ValueError, match=r"range to \['E'\]"):
        adapter.sample(bank, "morris", 8, seed=0)
    assert len(adapter.sample(bank, "sobol", 8, seed=0)) == 24


@pytest.mark.parametrize("method", METHODS)
def test_constraints_need_an_explicit_choice(method):
    bank, n = neuron_bank(constraints=["g_Na > 1e-7"]), METHODS[method]
    with pytest.raises(ValueError, match='constraints="ignore"'):
        adapter.sample(bank, method, n, seed=0)
    with pytest.warns(UserWarning, match="break the bank's constraints"):
        warned = adapter.sample(bank, method, n, seed=0, constraints="warn")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", "Morris overstates")
        df = adapter.sample(bank, method, n, seed=0, constraints="ignore")
    pd.testing.assert_frame_equal(df, warned)
    assert not bank.is_feasible(df).all()  # no row was dropped
    with pytest.raises(ValueError, match="constraints must be"):
        adapter.sample(bank, method, n, constraints="drop")


def test_an_explicit_loguniform_prior_is_log_transformed_once():
    p = S(1e-7, is_sampled=True, distribution=stats.loguniform(1e-9, 1e-5))
    bank = ParameterBank({"g": p})
    assert bank.log_scale_mask.all()
    problem = adapter.to_salib_problem(bank)
    assert problem["dists"] == ["logunif"]
    np.testing.assert_allclose(problem["bounds"], [[1e-9, 1e-5]], rtol=1e-12)
    g = adapter.sample(bank, "latin", 400, seed=0).g
    counts, _ = np.histogram(np.log10(g), bins=[-9, -8, -7, -6, -5])
    np.testing.assert_allclose(counts, 100, atol=1)


def test_morris_warns_about_parameters_with_few_values():
    bank = ParameterBank(
        {
            "flag": S(True, is_sampled=True),
            "n_seg": S(3, is_sampled=True, range=(1, 9)),
            "n_syn": S(100, is_sampled=True, range=(1, 500)),
            "x": S(0.5, is_sampled=True, range=(0.0, 1.0)),
        }
    )
    with pytest.warns(UserWarning, match=r"overstates.*\['flag', 'n_seg'\]"):
        adapter.sample(bank, "morris", 4, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        adapter.sample(bank, "latin", 4, seed=0)


def test_unit_points_must_be_usable_quantiles():
    bank = ParameterBank({"E": S(0.0, is_sampled=True, distribution=stats.norm())})
    with pytest.raises(ValueError, match=r"range to \['E'\]"):
        adapter.from_salib_unit(bank, np.array([[0.5], [1.0]]))
    for bad in (-65.0, np.nan):
        with pytest.raises(ValueError, match=r"in \[0, 1\]"):
            adapter.from_salib_unit(bank, np.array([[0.5], [bad]]))


# ---------------------------------------------------------------- analyze


@pytest.mark.filterwarnings("ignore:FAST confidence intervals")
@pytest.mark.parametrize("method", METHODS)
def test_analyze_finds_the_influential_parameter(method):
    bank = neuron_bank()
    n = {"sobol": 256, "morris": 20, "fast": 257, "latin": 1000}[method]
    df = adapter.sample(bank, method, n, seed=0)
    result = adapter.analyze(bank, method, np.log10(df.g_Na) + 0.01 * df.E_L, df)
    assert list(result.index) == bank.dim_names
    if method == "morris":
        # The effect of moving through the whole range: 4 decades.
        assert result.loc["g_Na", "mu"] == pytest.approx(4.0)
        assert result.loc["C_m", "mu_star"] == pytest.approx(0.0, abs=1e-9)
    else:
        assert result.S1.idxmax() == "g_Na"
        assert result.loc["g_Na", "S1"] == pytest.approx(1.0, abs=0.06)


def test_sobol_indices_match_ishigami():
    """Analytic values for a=7, b=0.1."""
    bank = ishigami_bank()
    df = adapter.sample(bank, "sobol", 4096, seed=1, calc_second_order=True)
    y = ishigami(df)
    result = adapter.analyze(bank, "sobol", y, df)
    np.testing.assert_allclose(result.S1, [0.3139, 0.4424, 0.0], atol=0.02)
    np.testing.assert_allclose(result.ST, [0.5576, 0.4424, 0.2437], atol=0.02)
    pairs = adapter.analyze(bank, "sobol", y, df, second_order=True)
    assert list(pairs.index) == [("x1", "x2"), ("x1", "x3"), ("x2", "x3")]
    np.testing.assert_allclose(pairs.S2, [0.0, 0.2437, 0.0], atol=0.03)


def test_matches_calling_salib_directly():
    from SALib.analyze import sobol as sobol_analyze
    from SALib.sample import sobol as sobol_sample

    bank = ishigami_bank()
    df = adapter.sample(bank, "sobol", 256, seed=1)
    salib_seed = df.attrs[adapter.ATTRS_KEY]["salib_seed"]
    problem = adapter.to_salib_problem(bank)
    x = sobol_sample.sample(problem, 256, calc_second_order=False, seed=salib_seed)
    np.testing.assert_allclose(bank.to_array(df), x, atol=1e-12)
    expected = sobol_analyze.analyze(problem, ishigami(df), calc_second_order=False)
    ours = adapter.analyze(bank, "sobol", ishigami(df), df)
    np.testing.assert_allclose(ours.S1, expected["S1"], rtol=1e-9)


@pytest.mark.filterwarnings("ignore:FAST confidence intervals")
@pytest.mark.parametrize("method", METHODS)
def test_analysis_is_reproducible_and_leaves_numpy_seed_alone(method):
    bank = neuron_bank()
    np.random.seed(3)
    before = np.random.get_state()[1].copy()
    df = adapter.sample(bank, method, METHODS[method], seed=0)
    y = df.E_L.to_numpy()
    a, b = (adapter.analyze(bank, method, y, df) for _ in range(2))
    pd.testing.assert_frame_equal(a, b)
    c, d = (adapter.analyze(bank, method, y, df, seed=0) for _ in range(2))
    pd.testing.assert_frame_equal(c, d)
    np.testing.assert_array_equal(np.random.get_state()[1], before)


def test_design_options_are_carried_to_the_analysis():
    bank = ishigami_bank()
    df = adapter.sample(bank, "morris", 10, seed=0, num_levels=6)
    result = adapter.analyze(bank, "morris", df.x1, df)
    # A linear effect equals the range only if the same num_levels is used.
    assert result.loc["x1", "mu"] == pytest.approx(2 * np.pi)
    with pytest.raises(ValueError, match=r"num_levels.*sample\(\)"):
        adapter.analyze(bank, "morris", df.x1, df, num_levels=4)


def test_pairing_mistakes_are_caught():
    bank = ishigami_bank()
    df = adapter.sample(bank, "sobol", 16, seed=0)
    y = ishigami(df)

    def fails(match, method="sobol", y=y, df=df, bank=bank, **kwargs):
        with pytest.raises(ValueError, match=match):
            adapter.analyze(bank, method, y, df, **kwargs)

    fails("'sobol' design", method="morris")
    fails("not made by", df=pd.DataFrame(df.to_dict("list")))
    fails("do not match", df=df.sort_values("x1"))  # attrs survive sorting
    fails("do not match", df=df.iloc[:40], y=y[:40])
    fails("do not match", df=df.assign(x1=0.0))
    fails("do not match", bank=neuron_bank())
    fails("do not match", bank=ishigami_bank(high=1.0))
    fails("one value per row", y=y[:-1])
    fails("one value per row", y=np.c_[y, y])
    fails("3 non-finite", y=np.r_[np.nan, np.nan, np.inf, y[3:]])
    fails("index", y=pd.Series(y, index=df.index[::-1]))
    fails("calc_second_order=True", second_order=True)


def test_changed_fixed_values_are_caught():
    def bank(f=2e-12, v=(1.0, 2.0)):
        return ParameterBank(
            {
                "x": S(0.5, is_sampled=True, range=(0.0, 1.0)),
                "f": S(f),
                "v": IndependentVectorParameter(list(v)),
                "d": DerivedScalarParameter("x * f"),
            }
        )

    df = adapter.sample(bank(), "sobol", 16, seed=0)
    adapter.analyze(bank(), "sobol", df.x, df)
    adapter.analyze(bank(), "sobol", df.x, df.drop(columns=["f", "v"]))
    for other, name in [
        (bank(f=5e-12), "f"),
        (bank(v=(1.0, 3.0)), "v"),
        (bank(v=(1.0, 2.0, 3.0)), "v"),
    ]:
        with pytest.raises(ValueError, match=rf"fixed.*\['{name}'\]"):
            adapter.analyze(other, "sobol", df.x, df)
    with pytest.raises(ValueError, match=r"fixed.*\['f'\]"):
        adapter.analyze(bank(), "sobol", df.x, df.assign(f=5e-12))


def test_a_csv_table_is_checked_after_restoring_attrs(tmp_path):
    bank = ParameterBank(
        {"g": S(1e-8, is_sampled=True, range=(1e-9, 1e-7), scale="log"), "T": S(6.3)}
    )
    df = adapter.sample(bank, "sobol", 16, seed=0)
    expected = adapter.analyze(bank, "sobol", df.g, df)
    df.to_csv(tmp_path / "s.csv", index=False)
    saved = pd.read_csv(tmp_path / "s.csv")
    saved.attrs = adapter.sample(bank, "sobol", 16, seed=0).attrs
    pd.testing.assert_frame_equal(
        adapter.analyze(bank, "sobol", saved.g, saved), expected
    )
    bank["T"].value = 37.0
    with pytest.raises(ValueError, match=r"fixed.*\['T'\]"):
        adapter.analyze(bank, "sobol", saved.g, saved)


@pytest.mark.parametrize("value", [0.0, 1.0])
@pytest.mark.parametrize("method", METHODS)
def test_constant_output_has_no_variance_to_attribute(method, value):
    bank = neuron_bank()
    df = adapter.sample(bank, method, METHODS[method], seed=0)
    y = np.full(len(df), value)
    if method == "morris":
        assert (adapter.analyze(bank, method, y, df) == 0).all(axis=None)
    else:
        with pytest.raises(ValueError, match="constant"):
            adapter.analyze(bank, method, y, df)


def test_edits_to_tiny_si_values_are_caught():
    bank = neuron_bank()
    df = adapter.sample(bank, "sobol", 16, seed=0)
    with pytest.raises(ValueError, match="do not match"):
        adapter.analyze(bank, "sobol", df.E_L, df.assign(C_m=df.C_m * 1.001))


def test_samples_survive_extra_columns_and_pickling(tmp_path):
    bank = ishigami_bank()
    df = adapter.sample(bank, "sobol", 16, seed=0)
    df["rate"] = ishigami(df)
    df.to_pickle(tmp_path / "samples.pkl")
    again = pd.read_pickle(tmp_path / "samples.pkl")
    pd.testing.assert_frame_equal(
        adapter.analyze(bank, "sobol", df.rate, df),
        adapter.analyze(bank, "sobol", again.rate, again),
    )


# ---------------------------------------------------------------- imports


def test_salib_is_imported_lazily_and_a_missing_install_is_explained():
    code = (
        "import sys; sys.modules['SALib'] = None\n"
        "from jscip import IndependentScalarParameter as S, ParameterBank\n"
        "from jscip.adapters import salib\n"
        "b = ParameterBank({'a': S(0.5, is_sampled=True, range=(0, 1))})\n"
        "salib.to_salib_problem(b)\n"
        "try: salib.sample(b, 'latin', 4)\n"
        "except ImportError as e: print(e)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert (
        'pip install "jscip[salib] @ git+https://github.com/jmrfox/jscip.git"'
        in out.stdout
    )
