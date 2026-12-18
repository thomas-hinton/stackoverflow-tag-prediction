"""What each generated block of the documentation says about a Release.

``so-tagger docs`` rewrites, for one Release and its metrics files, the generated blocks of:

- the comparison report: ``report-source`` (the Release the figures come from, its commit, the
  data, and the version the hand-written analysis was last checked against), ``report-tables`` and
  ``report-charts`` (the chart images, with alt text and captions drawn from the same figures);
- the README: ``readme-suggest-example``, ``readme-pinned-release`` and ``readme-demo-example``,
  the version examples of the quickstarts;
- the operations guide: ``operations-production-release``, the Production release.

The mechanism (markers, checks, writing) is in ``so_tagger.doc_blocks``.
"""

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from so_tagger.doc_blocks import DocsError, Renderer, start_marker
from so_tagger.release import ReleaseError, check_release_tag, metric_value, shared_value
from so_tagger.report import (
    COMPARED_METRICS,
    TABLES_BLOCK,
    TAG_TABLE_SIZE,
    ranked_tags,
    report_tables,
    tagger_name,
)

REPOSITORY_URL = "https://github.com/thomas-hinton/stackoverflow-tag-prediction"

SOURCE_BLOCK = "report-source"
CHARTS_BLOCK = "report-charts"
ANALYSIS_ATTRIBUTE = "analysis-checked-against"
"""The attribute of the ``report-source`` start marker naming the Release the hand-written
analysis of the report was last checked against. Only a human changes it, after rereading the
prose against the figures."""

PUBLIC_API_URL = "https://so-tagger-api.onrender.com"
"""The API of the project's own deployment on Render (``render.yaml``)."""

_SUGGEST_EXAMPLE = """\
```json
{{"tagger":"linear","version":"{tag}","score_cutoff":0.45,\
"suggestions":[{{"tag":"python","score":0.999760417623193}},{{"tag":"json","score":0.9902810532193043}}],\
"below_cutoff":[{{"tag":"xml","score":0.42527367169696006}},{{"tag":"html","score":0.16023247404925262}},\
{{"tag":"iphone","score":0.10238565209620948}}]}}
```"""
"""The answer of ``POST /suggest`` to the README's quickstart Title; the Tuned cut-off and the
Scores are those of the v1.3.0 Linear tagger, which is deterministic."""

_PINNED_RELEASE_EXAMPLE = """\
```bash
SO_TAGGER_IMAGE_TAG={tag} docker compose up   # pins Release {tag} instead of the latest one
```"""

_DEMO_EXAMPLE = """\
```text
=== POST /suggest with the linear tagger at its Tuned cut-off: "How do I parse JSON in Python?"
{{
  "tagger": "linear",
  "version": "{tag}",
  "score_cutoff": 0.45,
  "suggestions": [
    {{
      "tag": "python",
      ...
```"""

_PRODUCTION_RELEASE = (
    "Production release: **[{tag}]({url})**, the latest published Release. Render serves it "
    "once both services have been redeployed; `curl -s {api}/health` shows the version the API "
    "actually serves."
)


@dataclass(frozen=True, slots=True)
class DocumentPaths:
    """The documents ``so-tagger docs`` rewrites."""

    report: Path
    readme: Path
    operations: Path
    charts_dir: Path
    """Where the report's charts are drawn; the report links to them relative to itself."""


def release_renderers(
    release_tag: str,
    metrics_files: Sequence[Mapping[str, Any]],
    paths: DocumentPaths,
    raw_questions: int | None = None,
) -> dict[Path, dict[str, Renderer]]:
    """The renderer of every generated block of every document, for ``release_tag``.

    ``raw_questions``, when given, is the number of Questions in the raw dataset, quoted next to
    the number of Questions the Taggers were trained and evaluated on.
    """
    tables = report_tables(metrics_files, release_tag)
    try:
        data = _data_sentence(metrics_files, raw_questions)
        commit = shared_value(metrics_files, "git_commit", optional=True)
        charts = _charts_block(release_tag, metrics_files, paths)
    except ReleaseError as error:
        raise DocsError(str(error)) from error
    except (KeyError, TypeError) as error:
        raise DocsError(f"The metrics file lacks what the docs need: {error}.") from error

    def source_block(attributes: Mapping[str, str]) -> str:
        analysis = _analysis_version(attributes, paths.report)
        lines = [
            f"**Figures from Release [{release_tag}]({release_url(release_tag)})**, commit "
            f"`{commit[:7] if commit else 'unknown'}`. Its Taggers were trained and evaluated "
            f"on {data}. The tables and charts of section 6 come from that Release.",
            "",
        ]
        if analysis == release_tag:
            lines.append("The hand-written analysis was last checked against this Release.")
        else:
            lines += [
                "> [!NOTE]",
                f"> The hand-written analysis was last checked against Release {analysis}, not "
                f"{release_tag}: the figures it quotes may differ from the tables and charts.",
            ]
        return "\n".join(lines)

    def fixed_text(template: str) -> Renderer:
        content = template.format(tag=release_tag, url=release_url(release_tag), api=PUBLIC_API_URL)
        return lambda _: content

    return {
        paths.report: {
            SOURCE_BLOCK: source_block,
            TABLES_BLOCK: lambda _: tables,
            CHARTS_BLOCK: lambda _: charts,
        },
        paths.readme: {
            "readme-suggest-example": fixed_text(_SUGGEST_EXAMPLE),
            "readme-pinned-release": fixed_text(_PINNED_RELEASE_EXAMPLE),
            "readme-demo-example": fixed_text(_DEMO_EXAMPLE),
        },
        paths.operations: {"operations-production-release": fixed_text(_PRODUCTION_RELEASE)},
    }


def release_url(release_tag: str) -> str:
    """The GitHub page of a Release."""
    return f"{REPOSITORY_URL}/releases/tag/{release_tag}"


def _data_sentence(metrics_files: Sequence[Mapping[str, Any]], raw_questions: int | None) -> str:
    """How many Questions and Supported tags the Taggers of the Release saw."""
    sizes = shared_value(metrics_files, "split_sizes")
    n_tags = shared_value(metrics_files, "n_supported_tags")
    total = sum(int(size) for size in sizes.values())
    parts = ", ".join(f"{int(size):,} {name}" for name, size in sizes.items())
    raw = f", out of {raw_questions:,} Questions in the dataset," if raw_questions else ""
    return f"{total:,} Questions with a Supported tag ({parts}){raw} and {n_tags} Supported tags"


def _analysis_version(attributes: Mapping[str, str], report: Path) -> str:
    """The Release the hand-written analysis was checked against, from the start marker."""
    example = f"<!-- {SOURCE_BLOCK}:start {ANALYSIS_ATTRIBUTE}=vX.Y.Z -->"
    version = attributes.get(ANALYSIS_ATTRIBUTE)
    if version is None:
        raise DocsError(
            f"{report}: {start_marker(SOURCE_BLOCK)} must name the Release the hand-written "
            f"analysis was last checked against, as in {example}."
        )
    try:
        check_release_tag(version)
    except ReleaseError as error:
        raise DocsError(f"{report}: {ANALYSIS_ATTRIBUTE}: {error}") from error
    return version


def _charts_block(
    release_tag: str, metrics_files: Sequence[Mapping[str, Any]], paths: DocumentPaths
) -> str:
    """The report's chart images, each with alt text and a caption drawn from the figures."""

    def link(name: str) -> str:
        return Path(os.path.relpath(paths.charts_dir / name, paths.report.parent)).as_posix()

    names = [tagger_name(metrics_file) for metrics_file in metrics_files]
    first = metrics_files[0]
    n_test = int(first["split_sizes"][first["split"]])
    values = {
        label: [metric_value(m["metrics"], path) for m in metrics_files]
        for label, path in COMPARED_METRICS
    }
    listed = ", ".join(
        f"{label} {' and '.join(f'{value:.2f}' for value in scores)}"
        for label, scores in values.items()
    )
    paragraphs = [
        f"![Grouped bar chart of the test metrics of the Taggers of Release {release_tag} on "
        f"{n_test} test Questions, one bar per Tagger ({', then '.join(names)}) for each "
        f"metric: {listed}.]({link('metrics-comparison.png')})"
    ]
    if len(metrics_files) == 2:
        label, scores = max(values.items(), key=lambda item: abs(item[1][0] - item[1][1]))
        paragraphs.append(
            f"*Look at {label}: the metric where the Taggers differ most ({scores[0]:.3f} for "
            f"the {names[0]}, {scores[1]:.3f} for the {names[1]}).*"
        )
    for name, metrics_file in zip(names, metrics_files, strict=True):
        paragraphs += _tag_chart(
            release_tag, name, metrics_file, link(f"{metrics_file['tagger']}-tag-f1.png")
        )
    return "\n\n".join(paragraphs)


def _tag_chart(
    release_tag: str, name: str, metrics_file: Mapping[str, Any], link: str
) -> list[str]:
    """The image of one Tagger's best and worst Supported tags, and its caption."""
    per_tag = metrics_file["metrics"]["per_tag"]
    best, worst = ranked_tags(per_tag)
    best, worst = best[:TAG_TABLE_SIZE], worst[:TAG_TABLE_SIZE]

    def span(ranked: list[tuple[str, Mapping[str, Any]]], direction: str) -> str:
        (first, first_metrics), (last, last_metrics) = ranked[0], ranked[-1]
        if first_metrics["f1"] == last_metrics["f1"]:
            return f"all at F1 {first_metrics['f1']:.2f}, from {first} to {last}"
        return (
            f"from {first} at {first_metrics['f1']:.2f} {direction} {last} at "
            f"{last_metrics['f1']:.2f}"
        )

    image = (
        f"![Two horizontal bar charts for the {name} of Release {release_tag}: on the left its "
        f"{len(best)} best Supported tags by test F1, {span(best, 'down to')}; on the right its "
        f"{len(worst)} worst, {span(worst, 'up to')}, each bar labelled with the number of test "
        f"Questions carrying the Tag.]({link})"
    )
    zero = sorted(int(m["support"]) for m in per_tag.values() if m["f1"] == 0)
    if not zero:
        tag, tag_metrics = worst[0]
        caption = (
            f"*Look at the n labels: no Supported tag of the {name} scores F1 0; the worst, "
            f"{tag}, has {int(tag_metrics['support'])} test Questions.*"
        )
    else:
        questions = f"{zero[0]}" if zero[0] == zero[-1] else f"{zero[0]} to {zero[-1]}"
        tags = "1 Supported tag" if len(zero) == 1 else f"{len(zero)} Supported tags"
        verb = "scores" if len(zero) == 1 else "score"
        caption = (
            f"*Look at the n labels: {tags} of the {name} {verb} F1 0, with {questions} test "
            "Questions each.*"
        )
    return [image, caption]
