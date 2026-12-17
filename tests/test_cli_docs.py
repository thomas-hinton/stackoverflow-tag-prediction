"""`so-tagger docs`: the generated blocks of the report, the README and the operations guide."""

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from so_tagger.cli import app

runner = CliRunner()
FIXTURES = Path(__file__).resolve().parent / "fixtures"
LINEAR = FIXTURES / "metrics" / "linear-metrics.json"
TRANSFORMER = FIXTURES / "metrics" / "transformer-metrics.json"
FIXTURE_DOCS = FIXTURES / "docs"


def copy_docs(tmp_path: Path) -> dict[str, Path]:
    """The fixture report, README and operations guide, copied to a temporary directory."""
    docs = tmp_path / "docs"
    shutil.copytree(FIXTURE_DOCS, docs)
    return {
        "report": docs / "report.md",
        "readme": docs / "README.md",
        "operations": docs / "operations.md",
    }


def run_docs(
    paths: dict[str, Path], *args: str | Path, release_tag: str = "v1.2.0", charts: bool = False
) -> Result:
    return runner.invoke(
        app,
        [
            "docs",
            *("--release-tag", release_tag),
            *("--metrics", str(LINEAR), "--metrics", str(TRANSFORMER)),
            *("--report", str(paths["report"])),
            *("--readme", str(paths["readme"])),
            *("--operations", str(paths["operations"])),
            "--charts" if charts else "--no-charts",
            *(str(arg) for arg in args),
        ],
    )


def block(text: str, name: str) -> str:
    """The text between the markers of the generated block ``name``."""
    start = text.index(f"<!-- {name}:start")
    start = text.index("\n", start) + 1
    return text[start : text.index(f"<!-- {name}:end -->")]


def test_docs_regenerates_the_report_tables_and_keeps_the_text_around_them(
    tmp_path: Path,
) -> None:
    paths = copy_docs(tmp_path)

    result = run_docs(paths)

    assert result.exit_code == 0, result.output
    text = paths["report"].read_text(encoding="utf-8")
    tables = block(text, "report-tables")
    assert "stale tables" not in tables
    assert "| micro-F1 | 0.509 | 0.512 |" in tables.splitlines()
    assert tables.splitlines()[0] == (
        "Generated from the metrics files of Release v1.2.0: "
        "test split (615 Questions, 12 Supported tags), commit 2d5663f."
    )
    original = (FIXTURE_DOCS / "report.md").read_text(encoding="utf-8")
    assert text.startswith(original[: original.index("stale source")])
    assert text.endswith(original[original.index("<!-- report-charts:end -->") :])
    assert "## Results\n\n<!-- report-tables:start -->\n" in text
    assert "<!-- report-tables:end -->\n\n### Charts\n\n<!-- report-charts:start -->\n" in text


def test_docs_names_the_reference_release_and_flags_an_analysis_written_for_another(
    tmp_path: Path,
) -> None:
    paths = copy_docs(tmp_path)

    result = run_docs(paths, "--raw-questions", "4609")

    assert result.exit_code == 0, result.output
    source = block(paths["report"].read_text(encoding="utf-8"), "report-source")
    assert source == (
        "**Reference Release: [v1.2.0](https://github.com/thomas-hinton/"
        "stackoverflow-tag-prediction/releases/tag/v1.2.0)**, commit `2d5663f`. Its Taggers "
        "were trained and evaluated on 4,100 Questions with a Supported tag (2,870 train, 615 "
        "validation, 615 test), out of 4,609 Questions in the dataset, and 12 Supported tags. "
        "Every table and chart of this report comes from that Release.\n"
        "\n"
        "> [!NOTE]\n"
        "> The hand-written analysis was last checked against Release v1.0.0, not v1.2.0: the "
        "figures it quotes may differ from the tables and charts.\n"
    )


def test_docs_says_when_the_analysis_was_checked_against_the_reference_release(
    tmp_path: Path,
) -> None:
    paths = copy_docs(tmp_path)

    result = run_docs(paths, release_tag="v1.0.0")

    assert result.exit_code == 0, result.output
    source = block(paths["report"].read_text(encoding="utf-8"), "report-source")
    assert "4,100 Questions with a Supported tag (2,870 train, 615 validation, 615 test) and" in (
        source
    )
    assert source.endswith("The hand-written analysis was last checked against this Release.\n")
    assert "[!NOTE]" not in source


def test_docs_needs_the_version_the_analysis_was_checked_against(tmp_path: Path) -> None:
    paths = copy_docs(tmp_path)
    report = paths["report"].read_text(encoding="utf-8")
    paths["report"].write_text(
        report.replace(" analysis-checked-against=v1.0.0", ""), encoding="utf-8"
    )

    result = run_docs(paths)

    assert result.exit_code == 1
    assert "analysis-checked-against=vX.Y.Z" in result.output
    assert str(paths["report"]) in result.output


def test_docs_names_the_release_in_the_readme_version_examples(tmp_path: Path) -> None:
    paths = copy_docs(tmp_path)

    result = run_docs(paths)

    assert result.exit_code == 0, result.output
    text = paths["readme"].read_text(encoding="utf-8")
    assert block(text, "readme-suggest-example") == (
        "```json\n"
        '{"tagger":"linear","version":"v1.2.0","suggestions":[{"tag":"python","score":'
        '0.9997604176231566},{"tag":"json","score":0.990281053219304}]}\n'
        "```\n"
    )
    assert block(text, "readme-pinned-release") == (
        "```bash\n"
        "SO_TAGGER_IMAGE_TAG=v1.2.0 docker compose up   # pins Release v1.2.0 instead of the "
        "latest one\n"
        "```\n"
    )
    assert '  "version": "v1.2.0",\n' in block(text, "readme-demo-example")
    original = (FIXTURE_DOCS / "README.md").read_text(encoding="utf-8")
    assert text.startswith(original[: original.index("stale example")])
    assert "<!-- readme-suggest-example:end -->\n\nHand-written paragraph.\n\n" in text


def test_docs_shows_the_latest_deployed_version_in_the_operations_guide(tmp_path: Path) -> None:
    paths = copy_docs(tmp_path)

    result = run_docs(paths)

    assert result.exit_code == 0, result.output
    text = paths["operations"].read_text(encoding="utf-8")
    assert block(text, "operations-deployed-version") == (
        "Latest deployed version: **[v1.2.0](https://github.com/thomas-hinton/"
        "stackoverflow-tag-prediction/releases/tag/v1.2.0)**. `curl -s "
        "https://so-tagger-api.onrender.com/health` shows the version the API actually "
        "serves.\n"
    )
    assert text.endswith(
        "<!-- operations-deployed-version:end -->\n\nMemory: 210 MiB, measured by hand.\n"
    )


def test_docs_embeds_the_charts_with_alt_text_and_captions_from_the_metrics(
    tmp_path: Path,
) -> None:
    paths = copy_docs(tmp_path)

    result = run_docs(paths)

    assert result.exit_code == 0, result.output
    charts = block(paths["report"].read_text(encoding="utf-8"), "report-charts")
    assert charts == (
        "![Grouped bar chart of the test metrics of the Taggers of Release v1.2.0 on 615 test "
        "Questions, one bar per Tagger (Linear tagger, then Transformer tagger) for each "
        "metric: micro-F1 0.51 and 0.51, macro-F1 0.41 and 0.41, P@1 0.61 and 0.61, P@3 0.31 "
        "and 0.31, P@5 0.21 and 0.21, R@1 0.45 and 0.45, R@3 0.62 and 0.62, R@5 0.69 and "
        "0.69.](images/report/metrics-comparison.png)\n"
        "\n"
        "*Look at micro-F1: the metric where the Taggers differ most (0.509 for the Linear "
        "tagger, 0.512 for the Transformer tagger).*\n"
        "\n"
        "![Two horizontal bar charts for the Linear tagger of Release v1.2.0: on the left its "
        "10 best Supported tags by test F1, from c# at 0.95 down to perl at 0.23; on the right "
        "its 10 worst, from git at 0.07 up to python at 0.79, each bar labelled with the "
        "number of test Questions carrying the Tag.](images/report/linear-tag-f1.png)\n"
        "\n"
        "*Look at the n labels: no Supported tag of the Linear tagger scores F1 0; the worst, "
        "git, has 21 test Questions.*\n"
        "\n"
        "![Two horizontal bar charts for the Transformer tagger of Release v1.2.0: on the left "
        "its 10 best Supported tags by test F1, from git at 0.95 down to python at 0.23; on the "
        "right its 10 worst, "
        "from c# at 0.07 up to perl at 0.79, each bar labelled with the number of test "
        "Questions carrying the Tag.](images/report/transformer-tag-f1.png)\n"
        "\n"
        "*Look at the n labels: no Supported tag of the Transformer tagger scores F1 0; the "
        "worst, c#, has 10 test Questions.*\n"
    )


def test_docs_counts_the_supported_tags_at_f1_zero_in_the_caption(tmp_path: Path) -> None:
    paths = copy_docs(tmp_path)
    linear = json.loads(LINEAR.read_text(encoding="utf-8"))
    for tag, support in (("git", 21), ("bash", 4), ("perl", 6)):
        linear["metrics"]["per_tag"][tag] = {
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "support": support,
        }
    zero_linear = tmp_path / "linear-metrics.json"
    zero_linear.write_text(json.dumps(linear), encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "docs",
            *("--release-tag", "v1.2.0", "--metrics", str(zero_linear)),
            *("--report", str(paths["report"]), "--readme", str(paths["readme"])),
            *("--operations", str(paths["operations"]), "--no-charts"),
        ],
    )

    assert result.exit_code == 0, result.output
    charts = block(paths["report"].read_text(encoding="utf-8"), "report-charts")
    assert (
        "*Look at the n labels: 3 Supported tags of the Linear tagger score F1 0, with 4 to 21 "
        "test Questions each.*"
    ) in charts


def test_docs_draws_the_charts_next_to_the_report(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib", reason="the charts need the `docs` dependency group")
    paths = copy_docs(tmp_path)
    charts_dir = tmp_path / "docs" / "images" / "report"

    result = run_docs(paths, "--charts-dir", charts_dir, charts=True)

    assert result.exit_code == 0, result.output
    expected = ["linear-tag-f1.png", "metrics-comparison.png", "transformer-tag-f1.png"]
    assert sorted(path.name for path in charts_dir.iterdir()) == expected
    for name in expected:
        assert (charts_dir / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize(
    ("document", "change", "message"),
    [
        (
            "readme",
            ("<!-- readme-pinned-release:end -->\n", ""),
            "the marker <!-- readme-pinned-release:end --> is missing",
        ),
        (
            "operations",
            ("<!-- operations-deployed-version:start -->\n", ""),
            "the marker <!-- operations-deployed-version:start --> is missing",
        ),
        (
            "report",
            (
                "<!-- report-tables:end -->\n",
                "<!-- report-tables:end -->\n<!-- report-tables:end -->\n",
            ),
            "the end marker of the block 'report-tables' appears 2 times",
        ),
        (
            "report",
            (
                "<!-- report-charts:start -->\nstale charts\n<!-- report-charts:end -->",
                "<!-- report-charts:end -->\nstale charts\n<!-- report-charts:start -->",
            ),
            "the marker <!-- report-charts:end --> comes before <!-- report-charts:start -->",
        ),
    ],
)
def test_docs_fails_on_a_missing_or_unbalanced_marker_and_writes_nothing(
    tmp_path: Path, document: str, change: tuple[str, str], message: str
) -> None:
    paths = copy_docs(tmp_path)
    broken = paths[document]
    broken.write_text(broken.read_text(encoding="utf-8").replace(*change), encoding="utf-8")
    before = {name: path.read_text(encoding="utf-8") for name, path in paths.items()}

    result = run_docs(paths)

    assert result.exit_code == 1
    assert f"Error: {broken}: {message}" in result.output
    assert {name: path.read_text(encoding="utf-8") for name, path in paths.items()} == before


def test_docs_run_twice_with_the_same_input_changes_nothing(tmp_path: Path) -> None:
    paths = copy_docs(tmp_path)
    assert run_docs(paths).exit_code == 0
    first = {name: path.read_bytes() for name, path in paths.items()}

    result = run_docs(paths)

    assert result.exit_code == 0, result.output
    assert {name: path.read_bytes() for name, path in paths.items()} == first
    assert result.output.count("Unchanged: ") == 3


def test_docs_describes_ten_worst_supported_tags_all_at_f1_zero(tmp_path: Path) -> None:
    paths = copy_docs(tmp_path)
    linear = json.loads(LINEAR.read_text(encoding="utf-8"))
    for tag_metrics in linear["metrics"]["per_tag"].values():
        tag_metrics.update(f1=0.0, precision=0.0, recall=0.0)
    zero_linear = tmp_path / "linear-metrics.json"
    zero_linear.write_text(json.dumps(linear), encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "docs",
            *("--release-tag", "v1.2.0", "--metrics", str(zero_linear)),
            *("--report", str(paths["report"]), "--readme", str(paths["readme"])),
            *("--operations", str(paths["operations"]), "--no-charts"),
        ],
    )

    assert result.exit_code == 0, result.output
    charts = block(paths["report"].read_text(encoding="utf-8"), "report-charts")
    assert "on the right its 10 worst, all at F1 0.00, from git to python," in charts
    assert "12 Supported tags of the Linear tagger score F1 0, with 10 to 21 test" in charts
