"""Command-line interface of the project."""

import json
import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any

import typer
import uvicorn

from so_tagger import __version__
from so_tagger.api import create_app, load_taggers, suggest_response
from so_tagger.collection import (
    API_URL,
    KEYLESS_QUOTA,
    CollectionError,
    StackExchangeApi,
    check_caps,
    collect_questions,
)
from so_tagger.comparison import ComparisonError, compare_with_production
from so_tagger.config import DEFAULT_CONFIG_PATH, ConfigError, load_config
from so_tagger.dataset import (
    DatasetError,
    append_raw_questions,
    prepare_questions,
    read_prepared,
    read_questions,
    read_raw_questions,
    read_tag_ids,
    write_prepared,
)
from so_tagger.demo import (
    API_URL_ENV,
    DEFAULT_API_URL,
    DEFAULT_PORT,
    INSTALL_HINT,
    streamlit_command,
)
from so_tagger.doc_blocks import DocsError, render_documents, write_documents
from so_tagger.domain import TopTags
from so_tagger.evaluation import (
    EvaluationError,
    current_git_commit,
    evaluate_tagger,
    metrics_report,
    summary,
)
from so_tagger.outcome import CiConclusion, classify
from so_tagger.quality_gate import QualityGateError, check_quality_gate, read_metrics_file
from so_tagger.release import (
    RELEASE_NOTES_TEMPLATE,
    ReleaseError,
    check_release_tag,
    next_minor_version,
    package_tagger,
    release_notes,
)
from so_tagger.release_docs import DocumentPaths, release_renderers
from so_tagger.report import END_MARKER, START_MARKER, ReportError, embed_in_report, report_tables
from so_tagger.split import (
    SPLIT_NAMES,
    SplitError,
    extend_split,
    read_split,
    split_questions,
    write_split,
)
from so_tagger.taggers import TAGGER_KINDS, TaggerError, load_tagger, train_tagger
from so_tagger.template import TemplateError

DEFAULT_RAW_PATH = Path("data/stackoverflow_posts.csv")
DEFAULT_PREPARED_DIR = Path("data/prepared")
DEFAULT_SPLITS_DIR = Path("data/splits")
DEFAULT_TAGGERS_DIR = Path("artifacts")
DEFAULT_METRICS_DIR = Path("metrics")
DEFAULT_RELEASE_DIR = Path("dist")
DEFAULT_REPORT_PATH = Path("docs/report.md")
DEFAULT_README_PATH = Path("README.md")
DEFAULT_OPERATIONS_PATH = Path("docs/operations.md")
DEFAULT_REPORT_CHARTS_DIR = Path("docs/images/report")
DEFAULT_COMPARISON_PATH = DEFAULT_METRICS_DIR / "comparison.json"
DEFAULT_COMPARISON_TABLE_PATH = DEFAULT_METRICS_DIR / "comparison.md"
STACKEXCHANGE_KEY_ENV = "STACKEXCHANGE_KEY"

app = typer.Typer(
    help="Suggest Tags for a StackOverflow Question from its Title.",
    no_args_is_help=True,
)

ConfigOption = Annotated[
    Path, typer.Option("--config", help="Project configuration file.", dir_okay=False)
]


def _known_tagger_kind(kind: str) -> str:
    if kind not in TAGGER_KINDS:
        raise typer.BadParameter(
            f"Unknown Tagger kind '{kind}'; expected one of: {', '.join(TAGGER_KINDS)}."
        )
    return kind


def _known_split(name: str) -> str:
    if name not in SPLIT_NAMES:
        raise typer.BadParameter(
            f"Unknown split '{name}'; expected one of: {', '.join(SPLIT_NAMES)}."
        )
    return name


def _score_cutoff_in_range(score_cutoff: float | None) -> float | None:
    if score_cutoff is not None and not 0.0 <= score_cutoff <= 1.0:  # also rejects NaN
        raise typer.BadParameter(f"The Score cut-off must be in [0, 1], got {score_cutoff}.")
    return score_cutoff


def _non_empty_title(title: str) -> str:
    if not title.strip():
        raise typer.BadParameter("The Title must not be empty.")
    return title


TaggerOption = Annotated[
    str,
    typer.Option(
        "--tagger",
        help=f"Tagger kind: {', '.join(TAGGER_KINDS)}.",
        callback=_known_tagger_kind,
    ),
]


@contextmanager
def _user_errors() -> Iterator[None]:
    """Turn expected failures (bad configuration, bad data) into a clean error and exit code."""
    try:
        yield
    except (
        CollectionError,
        ComparisonError,
        ConfigError,
        DatasetError,
        DocsError,
        EvaluationError,
        QualityGateError,
        ReleaseError,
        ReportError,
        SplitError,
        TaggerError,
        TemplateError,
    ) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error


class _EchoHandler(logging.Handler):
    """Print log records to the standard error of the running command."""

    def emit(self, record: logging.LogRecord) -> None:
        typer.echo(self.format(record), err=True)


def _show_progress_messages() -> None:
    """Show the package's progress messages, such as the Transformer tagger's epoch log."""
    package_logger = logging.getLogger("so_tagger")
    package_logger.setLevel(logging.INFO)
    if not any(isinstance(handler, _EchoHandler) for handler in package_logger.handlers):
        package_logger.addHandler(_EchoHandler())


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"so-tagger {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Suggest Tags for a StackOverflow Question from its Title."""
    _show_progress_messages()


@app.command()
def collect(
    count: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Questions to collect. Defaults to `default_questions` in [collection].",
        ),
    ] = None,
    raw: Annotated[
        Path,
        typer.Option(help="Raw dataset CSV to append the collected Questions to.", dir_okay=False),
    ] = DEFAULT_RAW_PATH,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    api_url: Annotated[
        str, typer.Option(envvar="STACKEXCHANGE_API_URL", help="StackExchange API base URL.")
    ] = API_URL,
    check_only: Annotated[
        bool,
        typer.Option("--check-only", help="Check both caps, then stop without collecting."),
    ] = False,
    data_stats: Annotated[
        Path | None,
        typer.Option(
            help="Also write the data statistics file there: the raw Questions before and "
            "after the collection, and the Questions asked for, collected and appended.",
            dir_okay=False,
        ),
    ] = None,
) -> None:
    """Grow the raw dataset with StackOverflow Questions from the StackExchange API.

    Walks back in time from the oldest Question in the dataset, keeping Questions whose score
    reaches `min_score` in [collection], with any Tags, and appends them in the raw format,
    skipping post ids the dataset already holds. Runs above the per-run cap, or that would take
    the dataset above the total cap, are refused before any request; --check-only stops there.
    Sends the key in the STACKEXCHANGE_KEY environment variable when it is set. Collecting fewer
    Questions than asked is a warning; collecting none fails and leaves the dataset untouched,
    and writes no data statistics file.
    """
    with _user_errors():
        settings = load_config(config).collection
        requested = settings.default_questions if count is None else count
        if not raw.is_file():
            raise DatasetError(f"Raw dataset not found: {raw}")
        questions = read_raw_questions(raw)
        check_caps(requested, len(questions), settings)
        if check_only:
            typer.echo(
                f"{requested} Questions can be collected: the dataset would hold up to "
                f"{len(questions) + requested}, within both caps."
            )
            return
        key = os.environ.get(STACKEXCHANGE_KEY_ENV) or None
        if key is None:
            typer.echo(
                f"Warning: {STACKEXCHANGE_KEY_ENV} is not set: the StackExchange API allows "
                f"about {KEYLESS_QUOTA} requests a day without a key.",
                err=True,
            )
        collection = collect_questions(
            StackExchangeApi(api_url, key), questions, requested, settings.min_score
        )
        if not collection.new:
            reason = f": {collection.stop_reason}" if collection.stop_reason else ""
            raise CollectionError(
                f"No new Question collected{reason}. The raw dataset is unchanged.\n"
                + collection.report()
            )
        append_raw_questions(raw, (item.question for item in collection.new), read_tag_ids(raw))
        if data_stats is not None:
            stats = collection.data_stats(len(questions), len(read_raw_questions(raw)))
            _write_text(data_stats, _json_text(stats))
    typer.echo(collection.report())
    if len(collection.new) < requested:
        typer.echo(
            f"Warning: collected {len(collection.new)} of the {requested} Questions asked for: "
            f"{collection.stop_reason}.",
            err=True,
        )
    typer.echo(f"Raw dataset updated: {raw}")
    if data_stats is not None:
        typer.echo(f"Data statistics written to {data_stats}")


@app.command("raw-questions")
def raw_questions_command(
    raw: Annotated[
        Path,
        typer.Option(help="Raw dataset CSV, one row per (Question, Tag) pair.", dir_okay=False),
    ] = DEFAULT_RAW_PATH,
) -> None:
    """Print the number of Questions in the raw dataset, and nothing else.

    The pipeline quotes it in the regenerated report through `docs --raw-questions`.
    """
    with _user_errors():
        if not raw.is_file():
            raise DatasetError(f"Raw dataset not found: {raw}")
        count = len(read_raw_questions(raw))
    typer.echo(count)


@app.command()
def prepare(
    raw: Annotated[
        Path, typer.Option(help="Raw dataset CSV, one row per (Question, Tag) pair.")
    ] = DEFAULT_RAW_PATH,
    output_dir: Annotated[
        Path, typer.Option(help="Where to write the prepared Questions and Supported tags.")
    ] = DEFAULT_PREPARED_DIR,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
) -> None:
    """Group the raw rows into Questions and keep only their Supported tags.

    A Tag is a Supported tag when at least `data.frequency_cutoff` distinct Questions carry
    it; Questions left without any Supported tag are dropped.
    """
    with _user_errors():
        project = load_config(config)
        dataset = prepare_questions(read_raw_questions(raw), project.data.frequency_cutoff)
        write_prepared(dataset, output_dir)
    typer.echo(dataset.summary())
    typer.echo(f"Prepared dataset written to {output_dir}")


@app.command()
def split(
    prepared_dir: Annotated[
        Path, typer.Option(help="Prepared dataset written by `prepare`.")
    ] = DEFAULT_PREPARED_DIR,
    output_dir: Annotated[
        Path, typer.Option(help="Where to write train.jsonl, validation.jsonl and test.jsonl.")
    ] = DEFAULT_SPLITS_DIR,
    seed: Annotated[
        int | None, typer.Option(help="Override the seed from the configuration.")
    ] = None,
    previous_split: Annotated[
        Path | None,
        typer.Option(
            help="Split of the Production release (train.jsonl, validation.jsonl, test.jsonl) "
            "to extend rather than redraw.",
            file_okay=False,
        ),
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
) -> None:
    """Split the prepared Questions into the frozen train, validation and test sets.

    The split is stratified on Tags, uses the ratios in `[split]` and the configured seed, and
    is byte-identical across runs with the same input and seed. It fails if a Supported tag
    would be absent from the training split.

    With `--previous-split`, the split of the Production release, the split is append-only
    (ADR 0008): every Question of the Previous split keeps its set, Questions that left the
    prepared dataset leave it, and only new Questions are assigned. If a Supported tag is then
    absent from train, its validation Question with the smallest id moves to train; a Supported
    tag found only in the test split makes `split` fail. It prints how many Questions were kept,
    new, removed and moved. How to regenerate the split: see docs/operations.md.
    """
    with _user_errors():
        project = load_config(config)
        questions, supported_tags = read_prepared(prepared_dir)
        used_seed = project.seed if seed is None else seed
        if previous_split is None:
            dataset_split = split_questions(questions, supported_tags, project.split, used_seed)
            summary = dataset_split.summary()
        else:
            extended = extend_split(
                questions, supported_tags, read_split(previous_split), project.split, used_seed
            )
            dataset_split, summary = extended.split, extended.summary()
        write_split(dataset_split, output_dir)
    typer.echo(summary)
    typer.echo(f"Split written to {output_dir}")


@app.command()
def train(
    tagger: TaggerOption = "linear",
    splits_dir: Annotated[
        Path, typer.Option(help="Split written by `split` (train and validation sets are used).")
    ] = DEFAULT_SPLITS_DIR,
    output_dir: Annotated[
        Path | None,
        typer.Option(help="Where to save the Tagger directory. Defaults to artifacts/<tagger>."),
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    torch_threads: Annotated[
        int,
        typer.Option(
            envvar="SO_TAGGER_TORCH_THREADS",
            min=0,
            help="CPU threads PyTorch uses to train the Transformer tagger; overrides "
            "`num_threads` of the configuration. 0 keeps the configured value.",
        ),
    ] = 0,
) -> None:
    """Train a Tagger on the training split and save it as a Tagger directory.

    Hyperparameters come from the Tagger's section of the configuration. The transformer
    Tagger needs the `transformer` extra (`uv sync --extra transformer`). The Score cut-off is
    then tuned on the validation split: the cut-off from 0.01 to 0.99 (step 0.01) whose
    Suggestion lists reach the best micro-F1, the smallest one on ties. The test split is never
    read.
    """
    directory = output_dir or DEFAULT_TAGGERS_DIR / tagger
    with _user_errors():
        project = load_config(config)
        if torch_threads > 0:
            project = replace(
                project,
                transformer_tagger=replace(project.transformer_tagger, num_threads=torch_threads),
            )
        train_set = read_questions(splits_dir / "train.jsonl")
        validation_set = read_questions(splits_dir / "validation.jsonl")
        trained = train_tagger(tagger, train_set, validation_set, project)
        trained.save(directory)
    typer.echo(
        f"Trained the {tagger} Tagger on {len(train_set)} Questions "
        f"({len(trained.supported_tags)} Supported tags)."
    )
    typer.echo(
        f"Tuned the Score cut-off on {len(validation_set)} validation Questions: "
        f"{trained.score_cutoff:.2f} (validation micro-F1 "
        f"{trained.metadata.validation_micro_f1:.3f})."
    )
    typer.echo(f"Tagger saved to {directory}")


@app.command()
def evaluate(
    tagger: TaggerOption = "linear",
    tagger_dir: Annotated[
        Path | None,
        typer.Option(help="Tagger directory written by `train`. Defaults to artifacts/<tagger>."),
    ] = None,
    split_name: Annotated[
        str,
        typer.Option(
            "--split",
            help=f"Split to evaluate on: {', '.join(SPLIT_NAMES)}.",
            callback=_known_split,
        ),
    ] = "test",
    splits_dir: Annotated[
        Path, typer.Option(help="Split written by `split`.")
    ] = DEFAULT_SPLITS_DIR,
    output: Annotated[
        Path | None,
        typer.Option(
            help="Metrics file to write. Defaults to metrics/<tagger>-<split>.json.",
            dir_okay=False,
        ),
    ] = None,
) -> None:
    """Measure a saved Tagger on a split and write a metrics file (JSON).

    Suggestions come from the Suggestion policy at the Tagger's tuned Score cut-off. The file
    holds micro and macro scores, precision@k and recall@k, per-Tag scores and everything
    needed to trace the run; its schema is documented in docs/metrics.md.
    """
    metrics_path = output or DEFAULT_METRICS_DIR / f"{tagger}-{split_name}.json"
    with _user_errors():
        loaded = load_tagger(tagger_dir or DEFAULT_TAGGERS_DIR / tagger, kind=tagger)
        questions = read_questions(splits_dir / f"{split_name}.jsonl")
        metrics = evaluate_tagger(loaded, questions)
        report = metrics_report(loaded, split_name, len(questions), metrics, current_git_commit())
    _write_text(metrics_path, _json_text(report))
    typer.echo(
        f"Evaluated the {tagger} Tagger on {len(questions)} {split_name} Questions "
        f"(Score cut-off {loaded.score_cutoff:.2f})."
    )
    typer.echo(summary(metrics))
    typer.echo(f"Metrics written to {metrics_path}")


@app.command()
def gate(
    tagger: TaggerOption = "linear",
    metrics: Annotated[
        Path | None,
        typer.Option(
            help="Metrics file written by `evaluate` on the test split. "
            "Defaults to metrics/<tagger>-test.json.",
            dir_okay=False,
        ),
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
) -> None:
    """Fail unless the Tagger's test micro-F1 reaches its quality-gate floor.

    The floor of each Tagger kind is in `[quality_gate.min_test_micro_f1]` of the
    configuration. Exits with code 1, showing the value, the floor and the difference, when the
    test micro-F1 is below the floor.
    """
    with _user_errors():
        floors = load_config(config).quality_gate.min_test_micro_f1
        report = read_metrics_file(metrics or DEFAULT_METRICS_DIR / f"{tagger}-test.json")
        if report.get("tagger") != tagger:
            raise QualityGateError(
                f"The metrics file measures the {report.get('tagger')!r} Tagger, "
                f"not the '{tagger}' one."
            )
        result = check_quality_gate(report, floors)
    if not result.passed:
        typer.echo(f"Error: {result.message()}", err=True)
        raise typer.Exit(code=1)
    typer.echo(result.message())


@app.command()
def compare(
    production_dir: Annotated[
        Path,
        typer.Option(
            help="The Production release's Taggers: one Tagger directory per kind, named after "
            "it (e.g. linear/), extracted from the Release assets.",
            file_okay=False,
        ),
    ],
    candidate_dir: Annotated[
        Path,
        typer.Option(
            help="The Candidate's Taggers: one Tagger directory per kind, named after it.",
            file_okay=False,
        ),
    ] = DEFAULT_TAGGERS_DIR,
    taggers: Annotated[
        list[str] | None,
        typer.Option(
            "--tagger",
            help=f"Tagger kind to compare; repeat the option for several. Defaults to all: "
            f"{', '.join(TAGGER_KINDS)}.",
        ),
    ] = None,
    prepared_dir: Annotated[
        Path, typer.Option(help="Prepared dataset the Candidate was trained on.")
    ] = DEFAULT_PREPARED_DIR,
    splits_dir: Annotated[
        Path, typer.Option(help="Split the Candidate was trained on (its test set is used).")
    ] = DEFAULT_SPLITS_DIR,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    output: Annotated[
        Path, typer.Option(help="Comparison file to write (JSON).", dir_okay=False)
    ] = DEFAULT_COMPARISON_PATH,
    table: Annotated[
        Path, typer.Option(help="Markdown table to write.", dir_okay=False)
    ] = DEFAULT_COMPARISON_TABLE_PATH,
) -> None:
    """Fail unless the Candidate is not worse than the Production release.

    Both Taggers of each kind are evaluated on the Candidate's test split, with micro-F1 over the
    Candidate's Supported tags: a Supported tag the Production release does not know scores
    nothing for it. A kind passes when the Candidate's micro-F1 is at least the Production
    release's minus `[comparison] tolerance`; the comparison passes only when every kind passes.
    Writes the comparison file and the Markdown table (schema in docs/metrics.md) and prints the
    table; exits with code 1 and one line per regressing Tagger when it fails. The absolute
    floors are checked by `gate`, not here.
    """
    kinds = [_known_tagger_kind(kind) for kind in dict.fromkeys(taggers or TAGGER_KINDS)]
    with _user_errors():
        tolerance = load_config(config).comparison.tolerance
        _, supported_tags = read_prepared(prepared_dir)
        test = read_questions(splits_dir / "test.jsonl")
        comparison = compare_with_production(
            {kind: load_tagger(candidate_dir / kind, kind=kind) for kind in kinds},
            {kind: load_tagger(production_dir / kind, kind=kind) for kind in kinds},
            supported_tags,
            test,
            tolerance,
        )
    report = comparison.to_json(current_git_commit())
    markdown = comparison.markdown()
    _write_text(output, _json_text(report))
    _write_text(table, markdown)
    typer.echo(markdown, nl=False)
    typer.echo(f"Comparison written to {output} and {table}")
    if not comparison.passed:
        for failure in comparison.failures:
            typer.echo(f"Error: {failure.reason()}", err=True)
        raise typer.Exit(code=1)


@app.command()
def outcome(
    linear_gate: Annotated[
        str,
        typer.Option(
            help="Quality-gate verdict of the Linear tagger: passed or failed; anything else "
            "(empty, not-run) means that it is absent or unreadable."
        ),
    ] = "",
    transformer_gate: Annotated[
        str, typer.Option(help="Quality-gate verdict of the Transformer tagger, likewise.")
    ] = "",
    comparison: Annotated[
        Path,
        typer.Option(help="Comparison file written by `compare`; it may not exist."),
    ] = DEFAULT_COMPARISON_PATH,
    ci: Annotated[
        CiConclusion | None,
        typer.Option(
            help="Conclusion of the pull request's ci check. Without it, CI is not part of the "
            "verdict, as in a dry run."
        ),
    ] = None,
    markdown: Annotated[
        Path | None,
        typer.Option(
            help="Also write the outcome and its causes to this file, as Markdown.",
            dir_okay=False,
        ),
    ] = None,
) -> None:
    """Say whether a pipeline run passed, was rejected or stopped on an error, and why.

    Prints the outcome alone on the first line (`passed`, `rejected` or `error`), then one line
    per cause. Exits with code 0 when passed, 3 when rejected and 4 on an error. Any other code
    is a crash (1) or a bad call (2) of the command itself, to be treated as an error.

    Rejected: a quality gate, the comparison or CI failed, even when other evidence is missing.
    Error: none failed, but a verdict is missing or unreadable, which says nothing about the
    Candidate.
    """
    run_outcome = classify({"linear": linear_gate, "transformer": transformer_gate}, comparison, ci)
    typer.echo(run_outcome.text(), nl=False)
    if markdown is not None:
        _write_text(markdown, run_outcome.markdown())
    raise typer.Exit(code=run_outcome.name.exit_code)


@app.command()
def package(
    release_tag: Annotated[
        str,
        typer.Option(help="Release tag the Tagger is published under: vMAJOR.MINOR.PATCH."),
    ],
    tagger: TaggerOption = "linear",
    tagger_dir: Annotated[
        Path | None,
        typer.Option(help="Tagger directory written by `train`. Defaults to artifacts/<tagger>."),
    ] = None,
    metrics: Annotated[
        Path | None,
        typer.Option(
            help="Metrics file written by `evaluate`, copied as <tagger>-metrics.json.",
            dir_okay=False,
        ),
    ] = None,
    output_dir: Annotated[
        Path, typer.Option(help="Where to write the Release assets.", file_okay=False)
    ] = DEFAULT_RELEASE_DIR,
) -> None:
    """Turn a Tagger directory into the Release assets of a Release.

    Writes <tagger>-tagger.tar.gz, the Tagger directory whose metadata records the Release tag
    as its version, so that the API reports it. With --metrics, also writes
    <tagger>-metrics.json. The Tagger directory itself is left untouched.
    """
    with _user_errors():
        assets = package_tagger(
            tagger_dir or DEFAULT_TAGGERS_DIR / tagger,
            release_tag,
            output_dir,
            kind=tagger,
            metrics=metrics,
        )
    typer.echo(f"Packaged the {tagger} Tagger as version {release_tag}: {assets.archive}")
    if assets.metrics is not None:
        typer.echo(f"Metrics file copied to {assets.metrics}")


@app.command("next-version")
def next_version(
    latest_release_tag: Annotated[
        str | None,
        typer.Argument(
            help="Tag of the latest Release, vMAJOR.MINOR.PATCH; leave it out when there is none.",
            show_default=False,
        ),
    ] = None,
) -> None:
    """Print the next MINOR version, without the v: v1.2.0 gives 1.3.0, no Release gives 0.1.0.

    The pipeline versions its Candidate with it. PATCH and MAJOR versions are chosen by hand,
    through the CT workflow.
    """
    with _user_errors():
        version = next_minor_version(latest_release_tag)
    typer.echo(version)


@app.command("release-notes")
def release_notes_command(
    metrics: Annotated[
        list[Path],
        typer.Option(
            help="Metrics file written by `evaluate`, one per Tagger; repeat the option to "
            "compare several Taggers side by side.",
            dir_okay=False,
        ),
    ],
    run_url: Annotated[
        str | None, typer.Option(help="Link to the workflow run that trained the Taggers.")
    ] = None,
    release_tag: Annotated[
        str | None, typer.Option(help="Release the notes are for: vMAJOR.MINOR.PATCH.")
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    comparison: Annotated[
        Path | None,
        typer.Option(
            help="Comparison file written by `compare`: adds the data and the comparison with "
            "the Production release (a pipeline Release).",
            dir_okay=False,
        ),
    ] = None,
    data_stats: Annotated[
        Path | None,
        typer.Option(
            help="Data statistics file written by `collect --data-stats`: adds the raw "
            "Questions before and after the collection to the data (needs --comparison).",
            dir_okay=False,
        ),
    ] = None,
    repository: Annotated[
        str | None,
        typer.Option(help="GitHub repository (OWNER/NAME) whose images CD publishes."),
    ] = None,
    pull_request_url: Annotated[
        str | None, typer.Option(help="Link to the pull request the Release comes from.")
    ] = None,
    demo_url: Annotated[str | None, typer.Option(help="Public demo serving the Release.")] = None,
    template: Annotated[
        Path,
        typer.Option(help="Template of the Release notes.", dir_okay=False),
    ] = RELEASE_NOTES_TEMPLATE,
) -> None:
    """Print the Markdown notes of a Release, rendered from the versioned template.

    They hold a table comparing the Taggers side by side (test metrics, Score cut-offs,
    training times), the frequency cut-off, the dataset sizes, the commit, each Tagger's
    quality-gate verdict against the floors of the configuration and, when given, the version,
    the links to the run and the pull request, the published images and the public demo. With
    --comparison, they also hold the data before and after and each Tagger against the
    Production release, and with --data-stats the raw Questions before and after the
    collection. The metrics files must share the split, dataset and commit. Fails
    without printing anything when the template does not parse or leaves a placeholder
    unfilled.
    """
    with _user_errors():
        floors = load_config(config).quality_gate.min_test_micro_f1
        reports = [read_metrics_file(path) for path in metrics]
        compared = (
            None
            if comparison is None
            else _read_json_object(comparison, "comparison file", "compare")
        )
        stats = (
            None
            if data_stats is None
            else _read_json_object(data_stats, "data statistics file", "collect --data-stats")
        )
        notes = release_notes(
            reports,
            run_url,
            release_tag=release_tag,
            floors=floors,
            comparison=compared,
            data_stats=stats,
            repository=repository,
            pull_request_url=pull_request_url,
            demo_url=demo_url,
            template=template,
        )
    typer.echo(notes, nl=False)


def _read_json_object(path: Path, what: str, command: str) -> dict[str, Any]:
    """The JSON object in ``path``, a ``what`` written by ``command``, or a ``ReleaseError``."""
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ReleaseError(f"No {what} at {path}: run `{command}` first.") from error
    except (OSError, UnicodeDecodeError) as error:
        raise ReleaseError(f"Cannot read the {what} {path}: {error}.") from error
    except json.JSONDecodeError as error:
        raise ReleaseError(f"{path} is not a {what}: {error}.") from error
    if not isinstance(content, dict):
        raise ReleaseError(f"{path} is not a {what}: it is not a JSON object.")
    return content


@app.command("report-tables")
def report_tables_command(
    metrics: Annotated[
        list[Path],
        typer.Option(
            help="Metrics file of a Release (`<kind>-metrics.json`), one per Tagger; repeat the "
            "option to compare several Taggers side by side.",
            dir_okay=False,
        ),
    ],
    release_tag: Annotated[
        str | None,
        typer.Option(help="Release the metrics files come from, named in the first line."),
    ] = None,
    into: Annotated[
        Path | None,
        typer.Option(
            help=f"Report to update in place, between its {START_MARKER} and {END_MARKER} "
            "lines, instead of printing the tables.",
            dir_okay=False,
        ),
    ] = None,
) -> None:
    """Print the Markdown tables of the comparison report, generated from metrics files.

    They say which Release, split and commit the figures come from, then hold the Taggers'
    headline metrics side by side and the best and worst Supported tags of each Tagger by F1,
    with their support. The metrics files must share the split, dataset and commit.
    """
    with _user_errors():
        tables = report_tables([read_metrics_file(path) for path in metrics], release_tag)
        if into is not None:
            embed_in_report(into, tables)
    if into is None:
        typer.echo(tables, nl=False)
    else:
        typer.echo(f"Report tables written to {into}")


@app.command("report-charts")
def report_charts_command(
    metrics: Annotated[
        list[Path],
        typer.Option(
            help="Metrics file of a Release (`<kind>-metrics.json`), one per Tagger; repeat the "
            "option to compare several Taggers.",
            dir_okay=False,
        ),
    ],
    output_dir: Annotated[
        Path, typer.Option(help="Where to write the PNG charts.", file_okay=False)
    ] = DEFAULT_REPORT_CHARTS_DIR,
) -> None:
    """Draw the charts of the comparison report from metrics files, as PNG images.

    Writes metrics-comparison.png, a grouped bar chart of the Taggers' micro-F1, macro-F1, P@k
    and R@k, and <tagger>-tag-f1.png, each Tagger's best and worst Supported tags by F1. Needs
    matplotlib, from the `docs` dependency group (`uv sync --group docs`).
    """
    draw_report_charts = _report_charts_drawer()
    with _user_errors():
        written = draw_report_charts([read_metrics_file(path) for path in metrics], output_dir)
    for path in written:
        typer.echo(f"Chart written to {path}")


def _report_charts_drawer() -> Callable[[list[dict[str, Any]], Path], list[Path]]:
    """``draw_report_charts``, or a clean exit when matplotlib (the `docs` group) is missing."""
    try:
        from so_tagger.report_charts import draw_report_charts
    except ModuleNotFoundError as error:
        typer.echo(
            f"Error: {error.name} is missing: install the `docs` group (uv sync --group docs).",
            err=True,
        )
        raise typer.Exit(code=1) from error
    return draw_report_charts


@app.command("docs")
def docs_command(
    release_tag: Annotated[
        str, typer.Option(help="Release the documentation is brought in step with: vX.Y.Z.")
    ],
    metrics: Annotated[
        list[Path],
        typer.Option(
            help="Metrics file of the Release (`<kind>-metrics.json`), one per Tagger; repeat "
            "the option for each Tagger.",
            dir_okay=False,
        ),
    ],
    raw_questions: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Questions in the raw dataset, quoted in the report next to the Questions the "
            "Taggers were trained and evaluated on.",
        ),
    ] = None,
    report: Annotated[
        Path, typer.Option(help="Comparison report to update.", dir_okay=False)
    ] = DEFAULT_REPORT_PATH,
    readme: Annotated[
        Path, typer.Option(help="README to update.", dir_okay=False)
    ] = DEFAULT_README_PATH,
    operations: Annotated[
        Path, typer.Option(help="Operations guide to update.", dir_okay=False)
    ] = DEFAULT_OPERATIONS_PATH,
    charts: Annotated[
        bool,
        typer.Option(
            help="Also draw the report's charts (needs the `docs` dependency group).",
        ),
    ] = True,
    charts_dir: Annotated[
        Path | None,
        typer.Option(
            help="Where to write the report's PNG charts. Defaults to images/report/ next to "
            "the report.",
            file_okay=False,
        ),
    ] = None,
) -> None:
    """Bring the generated blocks of the documentation in step with a Release.

    Rewrites only the text between `<!-- NAME:start -->` and `<!-- NAME:end -->` lines: in the
    comparison report, where its figures come from, its tables and its charts; in the README,
    the version examples; in the operations guide, the Production release. Everything
    outside the markers is left byte for byte, and a second run with the same input changes
    nothing. A missing or unbalanced marker fails, naming the file and the marker, before any
    file is written. With --charts (the default), also redraws the report's charts.
    """
    paths = DocumentPaths(
        report, readme, operations, charts_dir or report.parent / "images" / "report"
    )
    draw_report_charts = _report_charts_drawer() if charts else None
    with _user_errors():
        check_release_tag(release_tag)
        metrics_files = [read_metrics_file(path) for path in metrics]
        documents = release_renderers(release_tag, metrics_files, paths, raw_questions)
        changed = render_documents(documents)
        drawn = draw_report_charts(metrics_files, paths.charts_dir) if draw_report_charts else []
        write_documents(changed)
    for path in documents:
        typer.echo(f"{'Updated' if path in changed else 'Unchanged'}: {path}")
    for path in drawn:
        typer.echo(f"Chart written to {path}")


@app.command()
def serve(
    host: Annotated[
        str, typer.Option(envvar="SO_TAGGER_HOST", help="Interface to listen on.")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option(envvar="SO_TAGGER_PORT", help="Port to listen on.")] = 8000,
    linear_dir: Annotated[
        Path,
        typer.Option(
            envvar="SO_TAGGER_LINEAR_DIR",
            help="Linear tagger directory written by `train`.",
            file_okay=False,
        ),
    ] = DEFAULT_TAGGERS_DIR / "linear",
    transformer_dir: Annotated[
        Path,
        typer.Option(
            envvar="SO_TAGGER_TRANSFORMER_DIR",
            help="Transformer tagger directory written by `train` (needs the transformer extra).",
            file_okay=False,
        ),
    ] = DEFAULT_TAGGERS_DIR / "transformer",
    torch_threads: Annotated[
        int,
        typer.Option(
            envvar="SO_TAGGER_TORCH_THREADS",
            min=0,
            help="CPU threads PyTorch uses for the Transformer tagger; 0 keeps its default.",
        ),
    ] = 0,
) -> None:
    """Serve the HTTP API; the interactive documentation is at /docs.

    Both Taggers are loaded once at startup. A missing Tagger directory leaves that Tagger
    unloaded: the API still starts, requests for it get a 503, and GET /health answers 503
    while the Linear tagger (the default) is missing. Each Tagger reports the version
    recorded in its metadata: the Release tag set by `package`, or `dev`.
    """
    with _user_errors():
        taggers = load_taggers({"linear": linear_dir, "transformer": transformer_dir})
    if torch_threads > 0 and "transformer" in taggers:
        import torch  # installed with the `transformer` extra, which loading it required

        torch.set_num_threads(torch_threads)
        typer.echo(f"PyTorch uses {torch_threads} CPU threads.")
    uvicorn.run(create_app(taggers), host=host, port=port)


@app.command()
def demo(
    api_url: Annotated[
        str, typer.Option(envvar=API_URL_ENV, help="Base URL of the API the demo calls.")
    ] = DEFAULT_API_URL,
    host: Annotated[
        str, typer.Option(envvar="SO_TAGGER_DEMO_HOST", help="Interface to listen on.")
    ] = "127.0.0.1",
    port: Annotated[
        int, typer.Option(envvar="SO_TAGGER_DEMO_PORT", help="Port to listen on.")
    ] = DEFAULT_PORT,
) -> None:
    """Serve the Streamlit demo UI, a thin client of a running API.

    The page calls only GET /taggers and POST /suggest on --api-url: start the API first
    (`so-tagger serve` or `docker compose up`). Needs the `demo` extra
    (`uv sync --extra demo`).
    """
    try:
        import httpx  # noqa: F401
        import streamlit  # noqa: F401
    except ModuleNotFoundError as error:
        typer.echo(
            f"Error: {error.name} is missing: install the `demo` extra ({INSTALL_HINT}).",
            err=True,
        )
        raise typer.Exit(code=1) from error
    typer.echo(f"Demo at http://{host}:{port}, calling the API at {api_url}", err=True)
    command = streamlit_command(host, port)
    # Become the Streamlit server, so that a container's stop signal reaches it directly.
    os.execve(command[0], command, {**os.environ, API_URL_ENV: api_url})


@app.command()
def suggest(
    title: Annotated[
        str,
        typer.Argument(
            help="Title of the Question to suggest Tags for.", callback=_non_empty_title
        ),
    ],
    tagger: TaggerOption = "linear",
    tagger_dir: Annotated[
        Path | None,
        typer.Option(help="Tagger directory written by `train`. Defaults to artifacts/<tagger>."),
    ] = None,
    score_cutoff: Annotated[
        float | None,
        typer.Option(
            help=(
                "Minimum Score, in [0, 1], a Top tag needs to become a Suggestion. "
                "Defaults to the Tagger's Tuned cut-off."
            ),
            callback=_score_cutoff_in_range,
            show_default=False,
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Print the POST /suggest response of the API as JSON: tagger, version, "
            "score_cutoff, suggestions and below_cutoff.",
        ),
    ] = False,
) -> None:
    """Print the Top tags of a Title, ranked by Score, and which of them are Suggestions.

    A Top tag is a Suggestion when its Score reaches the Score cut-off: the one chosen with
    --score-cutoff, or the Tagger's Tuned cut-off. A line above the table states the Score
    cut-off applied and whether it is the Tuned cut-off. With --json, the output is the
    response of the API's POST /suggest for the same Title, Tagger and Score cut-off.
    """
    with _user_errors():
        loaded = load_tagger(tagger_dir or DEFAULT_TAGGERS_DIR / tagger, kind=tagger)
        top = loaded.top_tags(title, score_cutoff)
    if as_json:
        typer.echo(suggest_response(loaded, top).model_dump_json(indent=2))
    else:
        typer.echo(
            _cutoff_line(top.score_cutoff, loaded.score_cutoff, chosen=score_cutoff is not None)
        )
        typer.echo(_as_table(top))


def _json_text(report: object) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False) + "\n"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _cutoff_line(applied: float, tuned: float, *, chosen: bool) -> str:
    if chosen:
        return f"Score cut-off: {applied:.3f}, chosen (the Tuned cut-off is {tuned:.3f})"
    return f"Score cut-off: {applied:.3f}, the Tuned cut-off"


def _as_table(top: TopTags) -> str:
    """The Top tags with their Score and whether each one is a Suggestion."""
    ranked = [(s, True) for s in top.suggestions] + [(s, False) for s in top.below_cutoff]
    width = max(len("Tag"), *(len(s.tag) for s, _ in ranked))
    rows = [f"{'Tag':<{width}}  Score  Suggestion"]
    rows += [
        f"{s.tag:<{width}}  {s.score:.3f}  {'yes' if suggested else 'no'}"
        for s, suggested in ranked
    ]
    return "\n".join(rows)
