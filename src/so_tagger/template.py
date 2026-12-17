"""A minimal Markdown template language: named placeholders and optional sections.

- ``{{name}}`` is replaced by the value of ``name``.
- ``{{#name}}`` ... ``{{/name}}`` is an optional section: kept when ``name`` has a value, dropped
  with everything inside it otherwise.
- ``{{! text }}`` is a comment, never rendered.

A section or comment tag alone on its line takes the whole line with it, so that sections can
wrap whole Markdown blocks without leaving blank lines behind.

Every name a template uses must be one the caller knows: an unknown name, or a placeholder whose
value is missing in a section that is kept, fails rather than rendering broken text. So does a
template that does not parse (an unclosed or mismatched section, a stray ``{{`` or ``}}``).
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass

NAME = r"[a-z][a-z0-9_]*"
_LINE_END = re.compile(r"[ \t]*(?:\n|$)")
_TAG = re.compile(r"\{\{(?P<kind>[#/!]?)(?P<body>(?:[^}]|\}(?!\}))*)\}\}")
_NAME = re.compile(NAME)


class TemplateError(ValueError):
    """A template does not parse, or uses a name that is unknown or left without a value."""


@dataclass(frozen=True, slots=True)
class _Placeholder:
    name: str
    line: int


@dataclass(frozen=True, slots=True)
class _Section:
    name: str
    line: int
    children: tuple["_Node", ...]


_Node = str | _Placeholder | _Section


def render(template: str, values: Mapping[str, str | None], source: str = "the template") -> str:
    """Render ``template`` with ``values``; a ``None`` value counts as no value.

    Raises ``TemplateError`` naming ``source`` and the line when the template does not parse,
    uses a name that is not a key of ``values``, or keeps a placeholder whose value is ``None``.
    """
    nodes = _parse(template, source)
    return "".join(_render(nodes, values, source))


def _parse(template: str, source: str) -> tuple[_Node, ...]:
    stack: list[tuple[str | None, int, list[_Node]]] = [(None, 0, [])]
    position = 0
    for tag in _TAG.finditer(template):
        kind, body = tag["kind"], tag["body"].strip()
        start, end = tag.start(), tag.end()
        if kind:
            # A section or comment tag alone on its line takes the whole line with it.
            line_start = template.rfind("\n", 0, start) + 1
            line_end = _LINE_END.match(template, end)
            if not template[line_start:start].strip(" \t") and line_end:
                start, end = line_start, line_end.end()
        _text(template[position:start], template, position, source, stack[-1][2])
        position = end
        line = template.count("\n", 0, tag.start()) + 1
        if kind == "!":
            continue
        if not _NAME.fullmatch(body):
            raise TemplateError(
                f"{source}, line {line}: '{tag[0]}' is not a placeholder: names are lower case "
                "letters, digits and underscores."
            )
        if kind == "#":
            stack.append((body, line, []))
        elif kind == "/":
            name, opened, children = stack.pop() if len(stack) > 1 else (None, 0, [])
            if name != body:
                expected = f"'{{{{/{name}}}}}' (opened line {opened})" if name else "no closing tag"
                raise TemplateError(
                    f"{source}, line {line}: '{{{{/{body}}}}}' closes no open section; "
                    f"expected {expected}."
                )
            stack[-1][2].append(_Section(body, opened, tuple(children)))
        else:
            stack[-1][2].append(_Placeholder(body, line))
    _text(template[position:], template, position, source, stack[-1][2])
    if len(stack) > 1:
        name, opened, _ = stack[-1]
        raise TemplateError(
            f"{source}, line {opened}: the section '{{{{#{name}}}}}' is never closed."
        )
    return tuple(stack[0][2])


def _text(text: str, template: str, offset: int, source: str, into: list[_Node]) -> None:
    for stray in ("{{", "}}"):
        index = text.find(stray)
        if index >= 0:
            line = template.count("\n", 0, offset + index) + 1
            raise TemplateError(f"{source}, line {line}: unmatched '{stray}'.")
    if text:
        into.append(text)


def _render(nodes: tuple[_Node, ...], values: Mapping[str, str | None], source: str) -> list[str]:
    parts: list[str] = []
    for node in nodes:
        if isinstance(node, str):
            parts.append(node)
            continue
        if node.name not in values:
            raise TemplateError(
                f"{source}, line {node.line}: nothing fills '{node.name}'. Known names: "
                f"{', '.join(sorted(values))}."
            )
        value = values[node.name]
        if isinstance(node, _Section):
            if value:
                parts += _render(node.children, values, source)
        elif value is None:
            raise TemplateError(
                f"{source}, line {node.line}: the placeholder '{node.name}' is left unfilled: "
                f"wrap it in a '{{{{#{node.name}}}}}' section if it is optional."
            )
        else:
            parts.append(value)
    return parts
