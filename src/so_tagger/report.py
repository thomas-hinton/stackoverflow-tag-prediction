"""The tables of the comparison report (``docs/report.md``), generated from metrics files.

``report_tables`` renders, from the metrics files of a Release, the Markdown that the report
embeds: where the figures come from, the Taggers' headline metrics side by side, then each
Tagger's best and worst Supported tags by F1. ``embed_in_report`` writes it between two marker
comments of the report, so the figures are never copied by hand; ``so-tagger docs`` regenerates
them with the other generated blocks of the documentation.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from so_tagger.doc_blocks import DocsError, end_marker, rewrite_blocks, start_marker
from so_tagger.release import (
    HEADLINE_METRICS,
    ReleaseError,
    check_release_tag,
    format_duration,
    markdown_row,
    metric_value,
    shared_value,
)

TAG_TABLE_SIZE = 10
"""How many of the best and of the worst Supported tags the report lists per Tagger."""

COMPARED_METRICS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("micro-F1", ("micro_f1",)),
    ("macro-F1", ("macro_f1",)),
    ("P@1", ("precision_at_k", "1")),
    ("P@3", ("precision_at_k", "3")),
    ("P@5", ("precision_at_k", "5")),
    ("R@1", ("recall_at_k", "1")),
    ("R@3", ("recall_at_k", "3")),
    ("R@5", ("recall_at_k", "5")),
)
"""The metrics of the grouped bar chart: label and path inside ``metrics``."""

TABLES_BLOCK = "report-tables"
START_MARKER = start_marker(TABLES_BLOCK)
END_MARKER = end_marker(TABLES_BLOCK)
"""The comments around the tables block of the report; everything between is replaced."""


class ReportError(ValueError):
    """The metrics files cannot be rendered as report tables, or embedded in the report."""


def report_tables(
    metrics_files: Sequence[Mapping[str, Any]], release_tag: str | None = None
) -> str:
    """The Markdown tables comparing the Taggers measured by ``metrics_files``, one per Tagger.

    The metrics files must share the split, the dataset and the commit, as the Taggers of one
    Release do. ``release_tag`` names the Release they come from in the first line.
    """
    if not metrics_files:
        raise ReportError("The report tables need at least one metrics file.")
    try:
        if release_tag is not None:
            check_release_tag(release_tag)
        source = _source(metrics_files, release_tag)
        names = [tagger_name(metrics_file) for metrics_file in metrics_files]
        rows = [
            markdown_row(label, [f"{metric_value(r['metrics'], path):.3f}" for r in metrics_files])
            for label, path in HEADLINE_METRICS
        ]
        rows += [
            markdown_row(
                "Suggestions per Question",
                [f"{r['metrics']['mean_suggestions_per_question']:.2f}" for r in metrics_files],
            ),
            markdown_row("Score cut-off", [f"{r['score_cutoff']:.2f}" for r in metrics_files]),
            markdown_row(
                "Training time", [format_duration(r.get("training_seconds")) for r in metrics_files]
            ),
        ]
        tag_tables = [
            line
            for name, metrics_file in zip(names, metrics_files, strict=True)
            for line in _tag_tables(name, metrics_file["metrics"]["per_tag"])
        ]
    except ReleaseError as error:
        raise ReportError(str(error)) from error
    except (KeyError, TypeError, ValueError) as error:
        raise ReportError(f"The metrics file lacks what the report needs: {error}.") from error
    return "\n".join(
        [
            source,
            "",
            "### Headline metrics",
            "",
            markdown_row("Metric", names),
            markdown_row("---", ["---"] * len(names)),
            *rows,
            "",
            "### Best and worst Supported tags by F1",
            "",
            *tag_tables,
        ]
    )


def embed_in_report(report: Path, tables: str) -> None:
    """Replace the block between the marker comments of ``report`` with ``tables``.

    The rest of the file is kept as it is. Raises ``ReportError``, leaving the file untouched,
    when the markers are missing or out of order.
    """
    try:
        text = report.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ReportError(f"No report at {report}.") from error
    try:
        text = rewrite_blocks(text, {TABLES_BLOCK: lambda _: tables}, report)
    except DocsError as error:
        raise ReportError(str(error)) from error
    report.write_text(text, encoding="utf-8")


def _source(metrics_files: Sequence[Mapping[str, Any]], release_tag: str | None) -> str:
    """One line saying where the figures come from: Release, split, dataset and commit."""
    split = shared_value(metrics_files, "split")
    n_questions = shared_value(metrics_files, "split_sizes")[split]
    n_tags = shared_value(metrics_files, "n_supported_tags")
    commit = shared_value(metrics_files, "git_commit", optional=True)
    origin = f"the metrics files of Release {release_tag}" if release_tag else "metrics files"
    return (
        f"Generated from {origin}: "
        f"{split} split ({n_questions} Questions, {n_tags} Supported tags), "
        f"commit {commit[:7] if commit else 'unknown'}."
    )


RankedTags = list[tuple[str, Mapping[str, Any]]]


def tagger_name(metrics_file: Mapping[str, Any]) -> str:
    """The display name of the Tagger a metrics file measures, e.g. ``Linear tagger``."""
    return f"{str(metrics_file['tagger']).capitalize()} tagger"


def ranked_tags(per_tag: Mapping[str, Mapping[str, Any]]) -> tuple[RankedTags, RankedTags]:
    """Every Supported tag with its per-Tag metrics, best F1 first, then worst F1 first.

    Ties on F1 go to the Tag with the larger support, then to the Tag name, so the order does
    not depend on the order of the metrics file.
    """
    best = sorted(per_tag.items(), key=lambda item: (-item[1]["f1"], -item[1]["support"], item[0]))
    worst = sorted(per_tag.items(), key=lambda item: (item[1]["f1"], -item[1]["support"], item[0]))
    return best, worst


def _tag_tables(name: str, per_tag: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The best and the worst Supported tags of one Tagger by test F1, as two tables."""
    best, worst = ranked_tags(per_tag)
    lines: list[str] = []
    for which, ranked in (("best", best), ("worst", worst)):
        lines += [
            f"#### {name}: {which} {TAG_TABLE_SIZE} Supported tags by F1",
            "",
            markdown_row("Rank", ["Tag", "F1", "Precision", "Recall", "Support"]),
            markdown_row("---", ["---"] * 5),
        ]
        lines += [
            markdown_row(
                str(rank),
                [
                    f"`{tag}`",
                    f"{tag_metrics['f1']:.3f}",
                    f"{tag_metrics['precision']:.3f}",
                    f"{tag_metrics['recall']:.3f}",
                    str(int(tag_metrics["support"])),
                ],
            )
            for rank, (tag, tag_metrics) in enumerate(ranked[:TAG_TABLE_SIZE], start=1)
        ]
        lines.append("")
    return lines
