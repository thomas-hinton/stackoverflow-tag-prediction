"""The comparison report: `report-tables` renders Markdown tables from metrics files."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from so_tagger.cli import app

runner = CliRunner()
FIXTURE_METRICS = Path(__file__).resolve().parent / "fixtures" / "metrics"
LINEAR = FIXTURE_METRICS / "linear-metrics.json"
TRANSFORMER = FIXTURE_METRICS / "transformer-metrics.json"


def report_tables(*args: str | Path) -> Result:
    return runner.invoke(app, ["report-tables", *(str(arg) for arg in args)])


def test_report_tables_compares_the_headline_metrics_side_by_side() -> None:
    result = report_tables("--metrics", LINEAR, "--metrics", TRANSFORMER)

    assert result.exit_code == 0, result.output
    for row in [
        "| Metric | Linear tagger | Transformer tagger |",
        "| micro-F1 | 0.509 | 0.512 |",
        "| macro-F1 | 0.409 | 0.412 |",
        "| micro-precision | 0.529 | 0.532 |",
        "| micro-recall | 0.489 | 0.492 |",
        "| P@1 | 0.611 | 0.611 |",
        "| P@3 | 0.306 | 0.306 |",
        "| P@5 | 0.211 | 0.211 |",
        "| R@1 | 0.453 | 0.453 |",
        "| R@3 | 0.619 | 0.619 |",
        "| R@5 | 0.694 | 0.694 |",
        "| Suggestions per Question | 1.47 | 1.47 |",
        "| Score cut-off | 0.45 | 0.24 |",
        "| Training time | 4 s | 28 min 21 s |",
    ]:
        assert row in result.output.splitlines()


def section(output: str, heading: str) -> list[str]:
    """The table rows below ``heading``, up to the next blank line after the table."""
    lines = output.splitlines()
    start = lines.index(heading) + 2
    end = next(i for i in range(start + 2, len(lines) + 1) if i == len(lines) or not lines[i])
    return lines[start:end]


def tag_column(rows: list[str]) -> list[str]:
    return [row.split(" | ")[1] for row in rows[2:]]


def test_report_tables_list_the_best_ten_supported_tags_of_each_tagger_by_f1() -> None:
    result = report_tables("--metrics", LINEAR, "--metrics", TRANSFORMER)

    assert result.exit_code == 0, result.output
    linear = section(result.output, "#### Linear tagger: best 10 Supported tags by F1")
    assert linear[0] == "| Rank | Tag | F1 | Precision | Recall | Support |"
    assert linear[2] == "| 1 | `c#` | 0.950 | 0.900 | 1.000 | 10 |"
    assert tag_column(linear) == [
        f"`{tag}`"
        for tag in ["c#", ".net", "python", "java", "sql", "css", "html", "php", "ruby", "perl"]
    ]
    transformer = section(result.output, "#### Transformer tagger: best 10 Supported tags by F1")
    assert tag_column(transformer)[:3] == ["`git`", "`bash`", "`perl`"]


def test_report_tables_list_the_worst_ten_supported_tags_of_each_tagger_worst_first() -> None:
    result = report_tables("--metrics", LINEAR, "--metrics", TRANSFORMER)

    linear = section(result.output, "#### Linear tagger: worst 10 Supported tags by F1")
    assert linear[2] == "| 1 | `git` | 0.070 | 0.350 | 0.120 | 21 |"
    assert tag_column(linear) == [
        f"`{tag}`"
        for tag in ["git", "bash", "perl", "ruby", "php", "html", "css", "sql", "java", "python"]
    ]
    transformer = section(result.output, "#### Transformer tagger: worst 10 Supported tags by F1")
    assert tag_column(transformer)[:2] == ["`c#`", "`.net`"]


def test_report_tables_name_the_release_split_and_commit_they_come_from() -> None:
    result = report_tables("--metrics", LINEAR, "--metrics", TRANSFORMER, "--release-tag", "v1.0.0")

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[0] == (
        "Generated from the metrics files of Release v1.0.0: "
        "test split (615 Questions, 12 Supported tags), commit 2d5663f."
    )


def test_report_tables_refuse_metrics_files_from_different_commits(tmp_path: Path) -> None:
    other = json.loads(TRANSFORMER.read_text(encoding="utf-8"))
    other["git_commit"] = "0123456789abcdef0123456789abcdef01234567"
    other_path = tmp_path / "transformer-metrics.json"
    other_path.write_text(json.dumps(other), encoding="utf-8")

    result = report_tables("--metrics", LINEAR, "--metrics", other_path)

    assert result.exit_code == 1
    assert "differ in 'git_commit'" in result.output


def test_report_tables_reject_an_invalid_release_tag() -> None:
    result = report_tables("--metrics", LINEAR, "--release-tag", "1.0")

    assert result.exit_code == 1
    assert "Invalid Release tag '1.0'" in result.output


def test_report_tables_replace_the_generated_block_of_a_report_in_place(tmp_path: Path) -> None:
    report = tmp_path / "report.md"
    report.write_text(
        "# Report\n\nIntro.\n\n<!-- report-tables:start -->\nstale tables\n"
        "<!-- report-tables:end -->\n\nDiscussion.\n",
        encoding="utf-8",
    )

    result = report_tables("--metrics", LINEAR, "--metrics", TRANSFORMER, "--into", report)

    assert result.exit_code == 0, result.output
    text = report.read_text(encoding="utf-8")
    assert text.startswith("# Report\n\nIntro.\n\n<!-- report-tables:start -->\n")
    assert text.endswith("<!-- report-tables:end -->\n\nDiscussion.\n")
    assert "stale tables" not in text
    assert "| micro-F1 | 0.509 | 0.512 |" in text.splitlines()
    assert str(report) in result.output


def test_report_tables_need_the_markers_to_update_a_report(tmp_path: Path) -> None:
    report = tmp_path / "report.md"
    report.write_text("# Report without markers\n", encoding="utf-8")

    result = report_tables("--metrics", LINEAR, "--into", report)

    assert result.exit_code == 1
    assert "<!-- report-tables:start -->" in result.output
    assert report.read_text(encoding="utf-8") == "# Report without markers\n"


def test_report_charts_draw_the_comparison_and_each_taggers_tag_chart(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib", reason="report-charts needs the `docs` dependency group")

    result = runner.invoke(
        app,
        [
            "report-charts",
            *("--metrics", str(LINEAR), "--metrics", str(TRANSFORMER)),
            *("--output-dir", str(tmp_path)),
        ],
    )

    assert result.exit_code == 0, result.output
    expected = ["metrics-comparison.png", "linear-tag-f1.png", "transformer-tag-f1.png"]
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(expected)
    for name in expected:
        assert (tmp_path / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert str(tmp_path / name) in result.output
