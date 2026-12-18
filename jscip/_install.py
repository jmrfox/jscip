"""The install command that error messages give for an optional extra."""

from __future__ import annotations

REPO = "git+https://github.com/jmrfox/jscip.git"


def install_hint(extra: str) -> str:
    """The pip command that installs jscip with ``extra``.

    jscip is not on PyPI, so the command installs it from GitHub.
    """
    return f'pip install "jscip[{extra}] @ {REPO}"'
