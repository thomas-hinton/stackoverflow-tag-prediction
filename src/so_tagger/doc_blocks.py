"""The generated blocks of the documentation, rewritten for a Release.

A generated block is the text between two marker lines of a Markdown file::

    <!-- report-tables:start -->
    ...generated, rewritten on every run...
    <!-- report-tables:end -->

``render_documents`` renders the inside of every block it is given a renderer for and leaves
everything else byte for byte, so the prose written by hand is never touched. A start marker may
carry ``key=value`` attributes (``<!-- report-source:start analysis-checked-against=v1.0.0 -->``),
values a human sets once by hand and that the renderer reads. Every file is checked before
``write_documents`` writes any: a missing, repeated or out-of-order marker fails, naming the file
and the marker, and leaves every file as it was.
"""

import re
from collections.abc import Callable, Mapping
from pathlib import Path


class DocsError(ValueError):
    """A document cannot be regenerated: a missing or unbalanced marker, or bad input."""


Renderer = Callable[[Mapping[str, str]], str]
"""Renders the inside of a block from the attributes of its start marker."""

_MARKER = re.compile(
    r"^<!-- (?P<name>[a-z0-9-]+):(?P<edge>start|end)"
    r"(?P<attributes>(?: [a-z0-9-]+=\S+)*) -->[ \t]*$",
    re.MULTILINE,
)


def start_marker(name: str) -> str:
    return f"<!-- {name}:start -->"


def end_marker(name: str) -> str:
    return f"<!-- {name}:end -->"


def rewrite_blocks(text: str, renderers: Mapping[str, Renderer], source: Path) -> str:
    """``text`` with the inside of each block named in ``renderers`` rendered again.

    ``source`` names the file in error messages.
    """
    for name, render in renderers.items():
        start, end, attributes = _locate(text, name, source)
        content = render(attributes).rstrip("\n")
        text = f"{text[:start]}{content}\n{text[end:]}"
    return text


def render_documents(documents: Mapping[Path, Mapping[str, Renderer]]) -> dict[Path, str]:
    """The new text of every document whose blocks render differently, keyed by path.

    Reads every document and checks every marker, writing nothing: a ``DocsError`` here leaves
    every file as it was.
    """
    rendered: dict[Path, str] = {}
    for path, renderers in documents.items():
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError as error:
            raise DocsError(f"No document at {path}.") from error
        new_text = rewrite_blocks(text, renderers, path)
        if new_text != text:
            rendered[path] = new_text
    return rendered


def write_documents(rendered: Mapping[Path, str]) -> None:
    """Write the texts returned by ``render_documents``."""
    for path, text in rendered.items():
        path.write_text(text, encoding="utf-8")


def _locate(text: str, name: str, source: Path) -> tuple[int, int, dict[str, str]]:
    """Where the inside of block ``name`` starts and ends, and its start marker's attributes."""
    markers = [match for match in _MARKER.finditer(text) if match["name"] == name]
    starts = [match for match in markers if match["edge"] == "start"]
    ends = [match for match in markers if match["edge"] == "end"]
    for edge, found, marker in (
        ("start", starts, start_marker(name)),
        ("end", ends, end_marker(name)),
    ):
        if not found:
            raise DocsError(
                f"{source}: the marker {marker} is missing. Each generated block needs a line "
                f"{start_marker(name)} and, below it, a line {end_marker(name)}."
            )
        if len(found) > 1:
            raise DocsError(
                f"{source}: the {edge} marker of the block '{name}' appears {len(found)} times; "
                "it must appear once."
            )
    start, end = starts[0], ends[0]
    if end.start() < start.end():
        raise DocsError(
            f"{source}: the marker {end_marker(name)} comes before {start_marker(name)}."
        )
    attributes = dict(
        attribute.split("=", 1) for attribute in start["attributes"].split() if attribute
    )
    return start.end() + 1, end.start(), attributes
