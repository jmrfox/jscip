"""Make jscip's docstrings read well on the API pages.

The docstrings use Sphinx roles and ``::`` code blocks. MkDocs renders
Markdown, so this griffe extension (listed in mkdocs.yml) turns
``:meth:`~jscip.ParameterBank.sample``` into ```sample``` and a closing
``::`` into ``:``.
"""

import re
from typing import Any

import griffe

ROLE = re.compile(r":(?:attr|class|data|exc|func|meth|mod):`(~?)([^`]+)`")
CODE_BLOCK = re.compile(r"::$", re.MULTILINE)


def to_markdown(text: str) -> str:
    """Replace Sphinx markup in ``text`` with Markdown."""
    text = ROLE.sub(
        lambda m: f"`{m[2].rsplit('.', 1)[-1] if m[1] else m[2]}`",
        text,
    )
    return CODE_BLOCK.sub(":", text)


class SphinxToMarkdown(griffe.Extension):
    """Rewrite each docstring as it is loaded."""

    def on_object(self, *, obj: griffe.Object, **kwargs: Any) -> None:
        if obj.docstring:
            obj.docstring.value = to_markdown(obj.docstring.value)
