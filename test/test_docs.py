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
import logging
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

FENCE = re.compile(
    r"(?P<skip><!-- docs-test: skip \([^\n]+\) -->\n+)?"
    r"^(?P<indent>[ ]*)```(?P<lang>\w+)(?P<info>[^\n]*)\n"
    r"(?P<body>.*?)^(?P=indent)```[ ]*$",
    re.MULTILINE | re.DOTALL,
)
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


@contextlib.contextmanager
def optional_packages():
    """Skip (or fail, in the docs CI job) when an optional package is missing."""
    try:
        yield
    except ImportError as e:
        missing = [k for k in OPTIONAL if k.lower() in str(e).lower()]
        if REQUIRE_ALL or not missing:
            raise
        pytest.skip(f"needs jscip[{OPTIONAL[missing[0]]}]")
    except SystemExit:  # how the examples stop when their package is missing
        if REQUIRE_ALL:
            pytest.fail("stopped early; is an optional package missing?")
        pytest.skip("needs an optional package")


@pytest.fixture(autouse=True)
def restore_logging():
    """Undo logging changes that docs code makes, such as logging.disable."""
    disabled = logging.root.manager.disable
    yield
    logging.disable(disabled)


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
        runpy.run_path(str(path), run_name="__main__")
    shown = EXAMPLES / "output" / f"{path.stem}.txt"
    if UPDATE:
        shown.write_text(out.getvalue().rstrip() + "\n", encoding="utf-8", newline="\n")
    expected = shown.read_text(encoding="utf-8")
    if path.stem not in VARIES:
        assert_same_output(expected, out.getvalue())


def test_gallery_shows_every_example():
    """Each example's source and output appear on the gallery page."""
    gallery = (ROOT / "docs" / "examples.md").read_text(encoding="utf-8")
    for path in EXAMPLES.glob("*.py"):
        assert f'--8<-- "examples/{path.name}"' in gallery
        if path.stem != "neuron_models":
            assert f'--8<-- "examples/output/{path.stem}.txt"' in gallery
