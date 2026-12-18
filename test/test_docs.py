"""Run the code in the docs and the examples, and check the output they show.

* Every ``python`` block of a page runs, top to bottom, in one namespace.
* A ``text`` block titled ``Output`` must match what the block above it
  prints. Numbers may differ by 2%. Use the title ``Example output`` when the
  result depends on library versions: the code still runs, but the text is
  not compared.
* ``<!-- docs-test: skip (reason) -->`` on the line above a block skips it.
* ``examples/output/*.txt`` holds the output shown in the examples gallery.

A page or example that needs an optional package is skipped when the package
is missing, or fails if ``DOCS_REQUIRE_ALL=1`` (as in the docs CI job).
``UPDATE_DOCS=1 pytest test/test_docs.py`` rewrites all the shown output.
"""

import contextlib
import io
import os
import re
import runpy
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
EXAMPLES = ROOT / "examples"
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
UPDATE = os.environ.get("UPDATE_DOCS") == "1"
REQUIRE_ALL = os.environ.get("DOCS_REQUIRE_ALL") == "1"
OPTIONAL = {
    "SALib": "salib",
    "bluepyopt": "bluepyopt",
    "cma": "cma",
    "deap": "deap",
    "optuna": "optuna",
    "pymoo": "pymoo",
    "pyarrow": "store",
    "sbi": "sbi",
    "torch": "sbi",
    "yaml": "yaml",
}
# Results of these come from a third-party optimizer or sampler, so they may
# change with its version. They are run but not compared.
VARIES = {
    "bluepyopt_passive_cell",
    "cma_fit_cell",
    "optuna_fit_cell",
    "pymoo_rate_energy",
    "salib_sensitivity",
    "sbi_passive_membrane",
}
# Coarse checks on those results, and on the tutorial's: what the prose
# claims, with room for a new library version to move the numbers.
WITHIN = "all(abs(a[n] / truth[n] - 1) < {tol} for n in {names})"
CHECKS = {
    "docs/tutorial.md": [
        "all(np.array(errors(best)) < 1.5)",
        WITHIN.format(tol=0.1, names="fit_bank.sampled").replace("a[", "best["),
    ],
    "bluepyopt_passive_cell": [
        'hof_to_dataframe(bank, hof, objective_names=["total"])["total"].min() < 1',
        'abs(hof_to_dataframe(bank, hof)["g_leak"].iloc[0] / 8e-9 - 1) < 0.1',
    ],
    "cma_fit_cell": [
        "fit.value < 0.3 and result.value < 0.3",
        WITHIN.format(tol=0.1, names="bank.sampled").replace("a[", "fit.best["),
    ],
    "optuna_fit_cell": [
        "study.best_value < 2",
        WITHIN.format(tol=0.15, names='["R_in", "tau"]').replace("a[", "best["),
    ],
    "pymoo_rate_energy": [
        'len(front) >= 50 and front["rate_err_Hz"].min() < 1',
    ],
    "salib_sensitivity": [
        'set(indices["ST"].nlargest(2).index) == {"g_Na", "g_K"}',
        'indices.loc["C_m", "ST"] < 0.05',
    ],
    "sbi_passive_membrane": [
        "all(df[n].quantile(0.05) <= truth[n] <= df[n].quantile(0.95)"
        ' for n in ["gL", "cm", "tau"])',
    ],
}

FENCE = re.compile(
    r"(?P<skip><!-- docs-test: skip \([^\n]+\) -->\n+)?"
    r"^(?P<indent>[ ]*)```(?P<lang>\w+)(?P<info>[^\n]*)\n"
    r"(?P<body>.*?)^(?P=indent)```[ ]*$",
    re.MULTILINE | re.DOTALL,
)
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def missing_package(error: BaseException | None) -> str | None:
    """The optional package whose absence caused ``error``, if any.

    Adapters re-raise the ``ModuleNotFoundError`` with their own message, so
    the chain of causes is searched. Other import errors, such as a misspelled
    name, are not about a missing package and are reported.
    """
    while error is not None:
        if isinstance(error, ModuleNotFoundError) and error.name:
            top = error.name.split(".")[0]
            if top in OPTIONAL:
                return top
        error = error.__cause__ or error.__context__
    return None


def check_results(key: str, namespace: dict) -> None:
    """Evaluate the coarse checks in CHECKS for a page or an example."""
    for check in CHECKS.get(key, []):
        assert eval(check, namespace), f"{key}: {check}"


@contextlib.contextmanager
def optional_packages():
    """Skip (or fail, in the docs CI job) when an optional package is missing."""
    try:
        yield
    except ImportError as e:
        missing = missing_package(e)
        if REQUIRE_ALL or missing is None:
            raise
        pytest.skip(f"needs the {OPTIONAL[missing]} extra")
    except SystemExit:  # how the examples stop when their package is missing
        if REQUIRE_ALL:
            pytest.fail("stopped early; is an optional package missing?")
        pytest.skip("needs an optional package")


def assert_same_output(shown: str, printed: str) -> None:
    """Compare two texts: words exactly, numbers within 2%, spacing ignored."""
    message = f"\n--- shown ---\n{shown}\n--- printed ---\n{printed}"
    assert NUMBER.sub("#", shown).split() == NUMBER.sub("#", printed).split(), message
    a, b = ([float(x) for x in NUMBER.findall(t)] for t in (shown, printed))
    assert a == pytest.approx(b, rel=0.02, abs=1e-15), message


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_page(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # pages write files such as cell.json
    text = page.read_text(encoding="utf-8")
    blocks = [
        m
        for m in FENCE.finditer(text)
        if not m["skip"] and "--8<--" not in m["body"]  # included files run elsewhere
    ]
    if not any(m["lang"] == "python" for m in blocks):
        pytest.skip("no Python code")
    namespace = {"__name__": "__main__"}
    printed = ""
    edits = []
    for m in blocks:
        body = textwrap.dedent(m["body"])
        if m["lang"] == "python":
            line = text.count("\n", 0, m.start("body"))
            code = compile("\n" * line + body, str(page), "exec")
            out = io.StringIO()
            with optional_packages(), contextlib.redirect_stdout(out):
                exec(code, namespace)
            printed = out.getvalue()
        elif m["lang"] == "text" and "utput" in m["info"]:
            if UPDATE:
                edits.append((m, textwrap.indent(printed.rstrip() + "\n", m["indent"])))
            elif 'title="Output"' in m["info"]:
                assert_same_output(body, printed)
            assert printed, f"{page.name}: an output block follows code that prints"
    check_results(page.relative_to(ROOT).as_posix(), namespace)
    for m, new in reversed(edits):
        text = text[: m.start("body")] + new + text[m.end("body") :]
    if edits:
        page.write_text(text, encoding="utf-8", newline="\n")


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.py")), ids=lambda p: p.stem)
def test_example(path, tmp_path, monkeypatch):
    if path.stem == "neuron_models":
        pytest.skip("the shared models; the other examples run them")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(EXAMPLES)
    out = io.StringIO()
    with optional_packages(), contextlib.redirect_stdout(out):
        namespace = runpy.run_path(str(path), run_name="__main__")
    shown = EXAMPLES / "output" / f"{path.stem}.txt"
    if UPDATE:
        shown.write_text(out.getvalue().rstrip() + "\n", encoding="utf-8", newline="\n")
    expected = shown.read_text(encoding="utf-8")
    if path.stem not in VARIES:
        assert_same_output(expected, out.getvalue())
    check_results(path.stem, namespace)


def test_gallery_shows_every_example():
    """Each example's source and output appear on the gallery page."""
    gallery = (ROOT / "docs" / "examples.md").read_text(encoding="utf-8")
    for path in EXAMPLES.glob("*.py"):
        assert f'--8<-- "examples/{path.name}"' in gallery
        if path.stem != "neuron_models":
            assert f'--8<-- "examples/output/{path.stem}.txt"' in gallery
