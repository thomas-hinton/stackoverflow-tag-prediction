"""The charts of the comparison report (``docs/report.md``), drawn from metrics files.

- ``metrics-comparison.png``: a grouped bar chart of every Tagger's micro-F1, macro-F1, P@k and
  R@k on the test split;
- ``<kind>-tag-f1.png``: per Tagger, its best and worst Supported tags by F1, with their support.

Needs matplotlib, from the ``docs`` dependency group (``uv sync --group docs``); the runtime
install and the Docker image never pull it.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from so_tagger.release import metric_value  # noqa: E402
from so_tagger.report import TAG_TABLE_SIZE, ReportError, ranked_tags, tagger_name  # noqa: E402

SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
TAGGER_COLORS = {"linear": "#257de0", "transformer": "#f47230"}
"""Reference categorical palette, first two slots (validated as a pair). A Tagger keeps its
color in every chart of the report."""
OTHER_COLOR = "#7a5cd6"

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


def draw_report_charts(metrics_files: Sequence[Mapping[str, Any]], output_dir: Path) -> list[Path]:
    """Draw every chart of the report into ``output_dir`` and return the files written."""
    if not metrics_files:
        raise ReportError("The report charts need at least one metrics file.")
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        written = [_metrics_comparison(metrics_files, output_dir / "metrics-comparison.png")]
        written += [
            _tag_f1(metrics_file, output_dir / f"{metrics_file['tagger']}-tag-f1.png")
            for metrics_file in metrics_files
        ]
    except ReportError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise ReportError(f"The metrics file lacks what the charts need: {error}.") from error
    return written


def _style(ax: Any) -> None:
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=TEXT_SECONDARY)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _save(fig: Any, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def _metrics_comparison(metrics_files: Sequence[Mapping[str, Any]], path: Path) -> Path:
    labels = [label for label, _ in COMPARED_METRICS]
    width = 0.8 / len(metrics_files)
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=110)
    fig.patch.set_facecolor(SURFACE)
    for index, metrics_file in enumerate(metrics_files):
        values = [metric_value(metrics_file["metrics"], key) for _, key in COMPARED_METRICS]
        offset = (index - (len(metrics_files) - 1) / 2) * width
        positions = [position + offset for position in range(len(labels))]
        bars = ax.bar(
            positions,
            values,
            width=width * 0.92,  # a surface gap between adjacent bars
            color=TAGGER_COLORS.get(str(metrics_file["tagger"]), OTHER_COLOR),
            label=tagger_name(metrics_file),
            zorder=2,
        )
        ax.bar_label(
            bars, labels=[f"{v:.2f}" for v in values], padding=2, fontsize=8, color=TEXT_PRIMARY
        )
    ax.set_xticks(range(len(labels)), labels, color=TEXT_PRIMARY)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Metric on the test split", color=TEXT_PRIMARY)
    ax.set_ylabel("Score (higher is better)", color=TEXT_PRIMARY)
    ax.set_title(
        f"Test metrics of the Taggers ({_test_size(metrics_files)} test Questions)",
        color=TEXT_PRIMARY,
        fontsize=11,
        loc="left",
    )
    ax.grid(True, axis="y", color=GRID, linewidth=0.8, zorder=0)
    _style(ax)
    ax.legend(loc="upper right", frameon=False, labelcolor=TEXT_PRIMARY, fontsize=9)
    return _save(fig, path)


def _test_size(metrics_files: Sequence[Mapping[str, Any]]) -> int:
    first = metrics_files[0]
    return int(first["split_sizes"][first["split"]])


def _tag_f1(metrics_file: Mapping[str, Any], path: Path) -> Path:
    best, worst = ranked_tags(metrics_file["metrics"]["per_tag"])
    color = TAGGER_COLORS.get(str(metrics_file["tagger"]), OTHER_COLOR)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), dpi=110, sharex=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, (which, ranked) in zip(axes, (("Best", best), ("Worst", worst)), strict=True):
        shown = ranked[:TAG_TABLE_SIZE]
        tags = [tag for tag, _ in shown]
        values = [float(tag_metrics["f1"]) for _, tag_metrics in shown]
        positions = list(range(len(shown)))
        bars = ax.barh(positions, values, height=0.75, color=color, zorder=2)
        ax.bar_label(
            bars,
            labels=[
                f"{v:.2f} (n={int(m['support'])})" for v, (_, m) in zip(values, shown, strict=True)
            ],
            padding=3,
            fontsize=8,
            color=TEXT_PRIMARY,
        )
        ax.set_yticks(positions, tags, color=TEXT_PRIMARY, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.25)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("F1 on the test split (n = test Questions with the Tag)", color=TEXT_PRIMARY)
        zero = sum(1 for _, tag_metrics in ranked if tag_metrics["f1"] == 0)
        title = f"{which} {len(shown)} Supported tags"
        if which == "Worst" and zero >= len(shown):
            title = (
                f"Worst: {zero} Supported tags at F1 0,\n"
                f"the {len(shown)} with most test Questions shown"
            )
        ax.set_title(title, color=TEXT_PRIMARY, fontsize=10, loc="left")
        ax.grid(True, axis="x", color=GRID, linewidth=0.8, zorder=0)
        _style(ax)
    axes[0].set_ylabel("Supported tag", color=TEXT_PRIMARY)
    fig.suptitle(
        f"{tagger_name(metrics_file)}: Supported tags by test F1",
        color=TEXT_PRIMARY,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    return _save(fig, path)
