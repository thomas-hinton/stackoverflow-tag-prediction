"""The Release asset convention: how a trained Tagger travels from training to the image.

A Release is tagged ``vMAJOR.MINOR.PATCH`` and carries, per Tagger kind:

- ``<kind>-tagger.tar.gz``: the Tagger directory, files at the archive root, with the Release
  tag written into ``metadata.json`` as the Tagger's ``version``;
- ``<kind>-metrics.json``: the metrics file ``evaluate`` wrote for that Tagger.

``package_tagger`` builds both assets from a Tagger directory and a metrics file. The Docker
image downloads the archives from the Release and extracts each into its own directory, which
``so-tagger serve`` then loads.
"""

import io
import json
import re
import shutil
import tarfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from so_tagger.collection import DATA_STATS_SCHEMA_VERSION
from so_tagger.quality_gate import check_quality_gate
from so_tagger.taggers.base import METADATA_FILE, TaggerMetadata
from so_tagger.template import render

RELEASE_TAG_PATTERN = re.compile(r"v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)")
"""A Release tag: semantic versioning with a leading ``v``, e.g. ``v0.1.0``."""


class ReleaseError(ValueError):
    """A Release tag or a Release asset does not follow the Release asset convention."""


@dataclass(frozen=True, slots=True)
class ReleaseAssets:
    """The files ``package_tagger`` wrote, ready to attach to a Release."""

    archive: Path
    metrics: Path | None


def tagger_archive_name(kind: str) -> str:
    return f"{kind}-tagger.tar.gz"


def metrics_asset_name(kind: str) -> str:
    return f"{kind}-metrics.json"


def check_release_tag(release_tag: str) -> str:
    """Return ``release_tag`` if it is ``vMAJOR.MINOR.PATCH``, raise ``ReleaseError`` if not."""
    if not RELEASE_TAG_PATTERN.fullmatch(release_tag):
        raise ReleaseError(
            f"Invalid Release tag '{release_tag}': expected vMAJOR.MINOR.PATCH, e.g. v0.1.0."
        )
    return release_tag


def next_minor_version(latest_release_tag: str | None) -> str:
    """The version after ``latest_release_tag``, a MINOR bump, without the ``v``.

    With no Release yet, it is the first MINOR version, ``0.1.0``.
    """
    if latest_release_tag is None:
        return "0.1.0"
    major, minor, _ = check_release_tag(latest_release_tag).removeprefix("v").split(".")
    return f"{major}.{int(minor) + 1}.0"


def package_tagger(
    tagger_dir: Path,
    release_tag: str,
    output_dir: Path,
    *,
    kind: str | None = None,
    metrics: Path | None = None,
) -> ReleaseAssets:
    """Write the Release assets of the Tagger saved in ``tagger_dir`` to ``output_dir``.

    The archive holds every file of the Tagger directory; its ``metadata.json`` records
    ``release_tag`` as the Tagger's version. ``tagger_dir`` itself is left untouched. When
    ``kind`` is given, the Tagger must be of that kind. When ``metrics`` is given, it must be a
    metrics file of the same Tagger kind, and it is copied as ``<kind>-metrics.json``.
    """
    check_release_tag(release_tag)
    metadata = replace(TaggerMetadata.read(tagger_dir), version=release_tag)
    if kind is not None and metadata.kind != kind:
        raise ReleaseError(f"{tagger_dir} holds a '{metadata.kind}' Tagger, not a '{kind}' one.")
    if metrics is not None:
        _check_metrics(metrics, metadata.kind)

    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir / tagger_archive_name(metadata.kind)
    _write_archive(tagger_dir, metadata, archive)
    metrics_asset = None
    if metrics is not None:
        metrics_asset = output_dir / metrics_asset_name(metadata.kind)
        shutil.copyfile(metrics, metrics_asset)
    return ReleaseAssets(archive=archive, metrics=metrics_asset)


HEADLINE_METRICS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("micro-F1", ("micro_f1",)),
    ("micro-precision", ("micro_precision",)),
    ("micro-recall", ("micro_recall",)),
    ("macro-F1", ("macro_f1",)),
    ("P@1", ("precision_at_k", "1")),
    ("P@3", ("precision_at_k", "3")),
    ("P@5", ("precision_at_k", "5")),
    ("R@1", ("recall_at_k", "1")),
    ("R@3", ("recall_at_k", "3")),
    ("R@5", ("recall_at_k", "5")),
)
"""The headline metrics of a Tagger, shared by the Release notes and the report: label and
path inside ``metrics``."""


RELEASE_NOTES_TEMPLATE = Path(__file__).resolve().parent / "templates" / "release-notes.md"
"""The versioned template of the Release notes: the only source of their layout."""

COMPARISON_SCHEMA_VERSION = 1
"""The schema of the comparison file ``compare`` writes and the notes read (``docs/metrics.md``)."""

_REPOSITORY_PATTERN = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


def release_notes(
    reports: Sequence[Mapping[str, Any]],
    run_url: str | None = None,
    *,
    release_tag: str | None = None,
    floors: Mapping[str, float] | None = None,
    comparison: Mapping[str, Any] | None = None,
    data_stats: Mapping[str, Any] | None = None,
    repository: str | None = None,
    pull_request_url: str | None = None,
    demo_url: str | None = None,
    template: Path = RELEASE_NOTES_TEMPLATE,
) -> str:
    """The Markdown notes of a Release, rendered from the versioned template.

    A table compares the Taggers side by side: one column per Tagger, in the order given, with
    their test metrics, Score cut-offs and training times. Below it come what the Taggers
    share: the Supported tag frequency cut-off, the dataset sizes, the commit they were
    evaluated on and, when given, the links to the workflow run and the pull request.

    Each optional part has its own section, kept only when what fills it is given:
    ``release_tag`` (the version heading), ``floors`` (each Tagger's quality-gate verdict),
    ``comparison`` (a comparison file written by ``compare``: the data before and after, and
    each Tagger against the Production release), ``data_stats`` (a data statistics file written
    by ``collect``: the raw Questions before and after, a row of the data section, so it needs
    ``comparison``), ``repository`` with ``release_tag`` (the images CD publishes) and
    ``demo_url``. Without a comparison file, the notes are those of a
    Release launched by hand from CT.

    ``template`` replaces the versioned template.
    Raises ``ReleaseError`` when a metrics file lacks a value, when two files measure the same
    Tagger kind, when the files were not measured on the same split, dataset and commit, or
    when the comparison file does not compare the same Tagger kinds, when the data statistics
    file is unusable or comes without a comparison file; ``TemplateError`` when the
    template does not parse or leaves a placeholder unfilled.
    """
    if not reports:
        raise ReleaseError("The Release notes need at least one metrics file.")
    if release_tag is not None:
        check_release_tag(release_tag)
    if repository is not None and not _REPOSITORY_PATTERN.fullmatch(repository):
        raise ReleaseError(f"Invalid repository '{repository}': expected OWNER/NAME.")
    try:
        kinds = [str(report["tagger"]) for report in reports]
        rows = [
            markdown_row(
                label, [f"{metric_value(report['metrics'], path):.3f}" for report in reports]
            )
            for label, path in HEADLINE_METRICS
        ]
        rows += [
            markdown_row(
                "Suggestions per Question",
                [f"{report['metrics']['mean_suggestions_per_question']:.2f}" for report in reports],
            ),
            markdown_row("Score cut-off", [f"{report['score_cutoff']:.2f}" for report in reports]),
            markdown_row(
                "Validation micro-F1",
                [f"{report['validation_micro_f1']:.3f}" for report in reports],
            ),
            markdown_row(
                "Training time",
                [format_duration(report.get("training_seconds")) for report in reports],
            ),
        ]
        shared = {
            name: shared_value(reports, name)
            for name in ("split", "frequency_cutoff", "n_supported_tags")
        }
        commit = shared_value(reports, "git_commit", optional=True)
        sizes = shared_value(reports, "split_sizes")
        dataset_sizes = ", ".join(
            f"{sizes[name]} {name}" for name in ("train", "validation", "test")
        )
    except ReleaseError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise ReleaseError(
            f"The metrics file lacks what the Release notes need: {error}."
        ) from error
    if len(set(kinds)) != len(kinds):
        raise ReleaseError(f"Each Tagger kind needs exactly one metrics file, got {kinds}.")
    kind_names = [kind.capitalize() for kind in kinds]
    names = [f"{name} tagger" for name in kind_names]
    values: dict[str, str | None] = {
        "release_tag": release_tag,
        "taggers_title": names[0] if len(names) == 1 else " and ".join(kind_names) + " taggers",
        "split": str(shared["split"]),
        "metrics_table": "\n".join(
            [markdown_row("Metric", names), markdown_row("---", ["---"] * len(names)), *rows]
        ),
        "frequency_cutoff": str(shared["frequency_cutoff"]),
        "n_supported_tags": str(shared["n_supported_tags"]),
        "dataset_sizes": dataset_sizes,
        "commit": str(commit or "unknown"),
        "run_url": run_url or None,
        "pull_request_url": pull_request_url or None,
        "quality_gate_table": None if floors is None else _gate_table(reports, floors),
        "images": _images(repository, release_tag) if repository and release_tag else None,
        "demo_url": demo_url or None,
        **_comparison_values(comparison, kinds, _raw_questions_row(data_stats, comparison)),
    }
    try:
        text = template.read_text(encoding="utf-8")
    except OSError as error:
        raise ReleaseError(
            f"Cannot read the Release notes template {template}: {error}."
        ) from error
    return render(text, values, str(template))


def _gate_table(reports: Sequence[Mapping[str, Any]], floors: Mapping[str, float]) -> str:
    """Each Tagger's test micro-F1 next to its quality-gate floor, with the verdict."""
    rows = []
    for report in reports:
        result = check_quality_gate(report, floors)
        rows.append(
            markdown_row(
                f"{result.tagger.capitalize()} tagger",
                [
                    f"{result.test_micro_f1:.4f}",
                    f"{result.floor:.4f}",
                    "passed" if result.passed else "**failed**",
                ],
            )
        )
    return "\n".join(
        [
            markdown_row("Tagger", ["Test micro-F1", "Floor", "Verdict"]),
            markdown_row("---", ["---:", "---:", "---"]),
            *rows,
        ]
    )


def _images(repository: str, release_tag: str) -> str:
    """The images CD publishes for a Release, as `cd.yml` tags them."""
    image = f"ghcr.io/{repository.lower()}"
    return "\n".join(
        [
            f"- **Full API** (both Taggers): `{image}:{release_tag}`",
            f"- **Light API** (Linear tagger only): `{image}:{release_tag}-linear`",
            f"- **Demo UI**: `{image}-demo:{release_tag}`",
        ]
    )


_COMPARISON_NAMES = (
    "comparison",
    "data_table",
    "added_tags",
    "removed_tags",
    "production_version",
    "comparison_verdict",
    "n_test_questions",
    "candidate_supported_tags",
    "tolerance",
    "comparison_table",
)


def _raw_questions_row(
    data_stats: Mapping[str, Any] | None, comparison: Mapping[str, Any] | None
) -> str | None:
    """The data section's row of raw Questions, from a data statistics file written by `collect`.

    The raw dataset before the collection is the Production release's.
    """
    if data_stats is None:
        return None
    if comparison is None:
        raise ReleaseError(
            "--data-stats needs --comparison: the raw Questions are a row of the data section, "
            "which only a pipeline Release has."
        )
    if data_stats.get("schema_version") != DATA_STATS_SCHEMA_VERSION:
        raise ReleaseError(
            f"The data statistics file has schema_version {data_stats.get('schema_version')!r}, "
            f"not {DATA_STATS_SCHEMA_VERSION}: write it again with `collect --data-stats`."
        )
    counts = []
    for name in ("raw_questions_before", "raw_questions_after"):
        count = data_stats.get(name)
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ReleaseError(
                f"The data statistics file lacks what the Release notes need: '{name}' is "
                f"{count!r}, not a number of Questions."
            )
        counts.append(str(count))
    return markdown_row("Questions in the raw dataset", counts)


def _comparison_values(
    comparison: Mapping[str, Any] | None, kinds: Sequence[str], raw_questions_row: str | None
) -> dict[str, str | None]:
    """What the data and comparison sections say, from a comparison file written by `compare`."""
    if comparison is None:
        return dict.fromkeys(_COMPARISON_NAMES)
    if comparison.get("schema_version") != COMPARISON_SCHEMA_VERSION:
        raise ReleaseError(
            f"The comparison file has schema_version {comparison.get('schema_version')!r}, "
            f"not {COMPARISON_SCHEMA_VERSION}: write it again with `compare`."
        )
    try:
        candidate, production = comparison["candidate"], comparison["production"]
        taggers = comparison["taggers"]
        if sorted(taggers) != sorted(kinds):
            raise ReleaseError(
                f"The comparison file compares the {', '.join(sorted(taggers))} Taggers, but "
                f"the metrics files measure the {', '.join(sorted(kinds))} ones."
            )
        production_version = str(production["version"])
        production_label = f"Production release ({production_version})"
        data_rows = [
            *([] if raw_questions_row is None else [raw_questions_row]),
            markdown_row(
                "Questions trained and tuned on",
                [str(production["n_questions"]), str(candidate["n_questions"])],
            ),
            markdown_row(
                "Supported tags",
                [str(production["n_supported_tags"]), str(candidate["n_supported_tags"])],
            ),
        ]
        tagger_rows = [
            markdown_row(
                f"{kind.capitalize()} tagger",
                [
                    f"{float(taggers[kind]['candidate_micro_f1']):.4f}",
                    f"{float(taggers[kind]['production_micro_f1']):.4f}",
                    f"{float(taggers[kind]['difference']):+.4f}",
                    "passed" if taggers[kind]["passed"] else "**failed**",
                ],
            )
            for kind in kinds
        ]
        values: dict[str, str | None] = {
            "comparison": "yes",
            "data_table": "\n".join(
                [
                    markdown_row("", [production_label, "This Release"]),
                    markdown_row("---", ["---:", "---:"]),
                    *data_rows,
                ]
            ),
            "added_tags": tag_list(comparison["supported_tags"]["added"]),
            "removed_tags": tag_list(comparison["supported_tags"]["removed"]),
            "production_version": production_version,
            "comparison_verdict": "passed" if comparison["passed"] else "failed",
            "n_test_questions": str(comparison["n_test_questions"]),
            "candidate_supported_tags": str(candidate["n_supported_tags"]),
            "tolerance": f"{float(comparison['tolerance']):.4f}",
            "comparison_table": "\n".join(
                [
                    markdown_row(
                        "Tagger", ["This Release", production_label, "Difference", "Verdict"]
                    ),
                    markdown_row("---", ["---:", "---:", "---:", "---"]),
                    *tagger_rows,
                ]
            ),
        }
    except ReleaseError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise ReleaseError(
            f"The comparison file lacks what the Release notes need: {error}."
        ) from error
    return values


def tag_list(tags: Sequence[str]) -> str:
    """Tags as inline code, comma-separated, or ``none``."""
    return ", ".join(f"`{tag}`" for tag in tags) or "none"


def markdown_row(label: str, cells: Sequence[str]) -> str:
    return "| " + " | ".join([label, *cells]) + " |"


def shared_value(reports: Sequence[Mapping[str, Any]], name: str, *, optional: bool = False) -> Any:
    """The value of ``name`` in every metrics file, which must be the same in all of them.

    A missing value raises ``KeyError``, unless ``optional``: it is then ``None`` everywhere.
    """
    values = [report.get(name) for report in reports]
    if not optional and values[0] is None:
        raise KeyError(name)
    if any(value != values[0] for value in values[1:]):
        raise ReleaseError(
            f"The Taggers cannot be compared: their metrics files differ in '{name}' "
            f"({', '.join(map(str, values))}). Evaluate them on the same split and commit."
        )
    return values[0]


def format_duration(seconds: float | None) -> str:
    """A training time such as ``12 s``, ``2 min 05 s`` or ``1 h 02 min 05 s``."""
    if seconds is None:
        return "unknown"
    minutes, secs = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} h {minutes:02d} min {secs:02d} s"
    if minutes:
        return f"{minutes} min {secs:02d} s"
    return f"{secs} s"


def metric_value(values: Mapping[str, Any], path: tuple[str, ...]) -> float:
    value: Any = values
    for key in path:
        value = value[key]
    return float(value)


def _check_metrics(path: Path, kind: str) -> None:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ReleaseError(f"No metrics file at {path}: run `evaluate` first.") from error
    except json.JSONDecodeError as error:
        raise ReleaseError(f"{path} is not a metrics file: {error}.") from error
    if not isinstance(report, dict) or "tagger" not in report:
        raise ReleaseError(f"{path} is not a metrics file: it has no 'tagger' key.")
    if report["tagger"] != kind:
        raise ReleaseError(
            f"{path} measures the '{report['tagger']}' Tagger, not the '{kind}' one."
        )


def _write_archive(tagger_dir: Path, metadata: TaggerMetadata, archive: Path) -> None:
    """Tar and gzip the Tagger directory, replacing its metadata with ``metadata``.

    Entries are sorted and carry no owner, so that the archive does not depend on who built it.
    """

    def anonymous(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    files = sorted(
        path
        for path in tagger_dir.rglob("*")
        if path.is_file() and path.relative_to(tagger_dir).as_posix() != METADATA_FILE
    )
    metadata_bytes = metadata.to_json().encode()
    with tarfile.open(archive, "w:gz") as tar:
        for path in files:
            tar.add(path, arcname=path.relative_to(tagger_dir).as_posix(), filter=anonymous)
        info = anonymous(tarfile.TarInfo(METADATA_FILE))
        info.size = len(metadata_bytes)
        info.mtime = int((tagger_dir / METADATA_FILE).stat().st_mtime)
        info.mode = 0o644
        tar.addfile(info, io.BytesIO(metadata_bytes))
