"""`so-tagger outcome`, the verdict on a whole pipeline run, through the CLI.

The rule is the table of the pipeline spec: each test gives the command the evidence a run leaves
behind and reads its printed output and its exit code.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from so_tagger.cli import app

runner = CliRunner()

PASSED, REJECTED, ERROR = 0, 3, 4
BAD_CALL = 2  # how Typer exits on a usage error, before the command runs


def comparison_report(**candidate_micro_f1: float) -> dict[str, Any]:
    """A comparison file as `compare` writes it, against a Production release at 0.5 everywhere."""
    scores = {"linear": 0.51, "transformer": 0.52, **candidate_micro_f1}
    taggers = {
        kind: {
            "candidate_micro_f1": score,
            "production_micro_f1": 0.5,
            "difference": score - 0.5,
            "tolerance": 0.01,
            "passed": score >= 0.49,
        }
        for kind, score in scores.items()
    }
    return {
        "schema_version": 1,
        "passed": all(score >= 0.49 for score in scores.values()),
        "tolerance": 0.01,
        "split": "test",
        "taggers": taggers,
    }


def write_comparison(directory: Path, report: object) -> Path:
    path = directory / "comparison.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def outcome(
    comparison: Path, *extra: str, linear: str = "passed", transformer: str = "passed"
) -> Result:
    return runner.invoke(
        app,
        [
            "outcome",
            "--linear-gate",
            linear,
            "--transformer-gate",
            transformer,
            "--comparison",
            str(comparison),
            *extra,
        ],
    )


def assert_outcome(result: Result, name: str, exit_code: int) -> str:
    """Check the machine-readable first line and the exit code; return the cause below it."""
    assert result.exit_code == exit_code, result.output
    first, _, cause = result.stdout.partition("\n")
    assert first == name
    assert cause.strip()
    return cause


def test_both_gates_and_the_comparison_passed_without_ci_is_passed(tmp_path: Path) -> None:
    result = outcome(write_comparison(tmp_path, comparison_report()))

    cause = assert_outcome(result, "passed", PASSED)
    assert "CI is not part of this verdict" in cause


def test_everything_passed_with_a_successful_ci_is_passed(tmp_path: Path) -> None:
    result = outcome(write_comparison(tmp_path, comparison_report()), "--ci", "success")

    assert "ci check succeeded" in assert_outcome(result, "passed", PASSED)


@pytest.mark.parametrize("verdict", ["", "not-run", "garbage"])
def test_a_missing_or_unreadable_gate_verdict_is_an_error(tmp_path: Path, verdict: str) -> None:
    result = outcome(tmp_path / "comparison.json", transformer=verdict)

    cause = assert_outcome(result, "error", ERROR)
    assert "transformer" in cause
    assert "linear" not in cause


def test_a_missing_comparison_file_after_both_gates_is_an_error(tmp_path: Path) -> None:
    result = outcome(tmp_path / "comparison.json")

    assert "no comparison file" in assert_outcome(result, "error", ERROR)


def test_a_failed_gate_is_a_rejection_naming_the_tagger(tmp_path: Path) -> None:
    result = outcome(write_comparison(tmp_path, comparison_report()), transformer="failed")

    cause = assert_outcome(result, "rejected", REJECTED)
    assert "Quality gate: the transformer Tagger" in cause
    assert "linear" not in cause


def test_a_failed_comparison_is_a_rejection_naming_the_regressing_tagger(tmp_path: Path) -> None:
    result = outcome(write_comparison(tmp_path, comparison_report(linear=0.4)))

    cause = assert_outcome(result, "rejected", REJECTED)
    assert "Comparison: The linear Tagger regresses" in cause
    assert "0.4000" in cause and "0.5000" in cause
    assert "transformer" not in cause


def test_a_failed_ci_is_a_rejection_saying_that_the_candidate_passed(tmp_path: Path) -> None:
    result = outcome(write_comparison(tmp_path, comparison_report()), "--ci", "failure")

    cause = assert_outcome(result, "rejected", REJECTED)
    assert "CI: " in cause
    assert "the quality gates passed and the comparison passed" in cause


@pytest.mark.parametrize("conclusion", ["cancelled", "timed-out", "missing"])
def test_a_ci_without_a_verdict_is_an_error(tmp_path: Path, conclusion: str) -> None:
    result = outcome(write_comparison(tmp_path, comparison_report()), "--ci", conclusion)

    assert conclusion in assert_outcome(result, "error", ERROR)


def test_every_rejection_cause_is_reported(tmp_path: Path) -> None:
    comparison = write_comparison(tmp_path, comparison_report(linear=0.4, transformer=0.3))

    result = outcome(comparison, "--ci", "failure", linear="failed")

    cause = assert_outcome(result, "rejected", REJECTED)
    assert "Quality gate: the linear Tagger" in cause
    assert "Comparison: The linear Tagger regresses" in cause
    assert "Comparison: The transformer Tagger regresses" in cause
    assert "the quality gate failed (linear) and the comparison failed" in cause


def test_a_failed_gate_without_a_comparison_file_is_a_rejection(tmp_path: Path) -> None:
    result = outcome(tmp_path / "comparison.json", linear="failed")

    cause = assert_outcome(result, "rejected", REJECTED)
    assert cause.startswith("Quality gate: the linear Tagger")
    assert "no comparison file" in cause


def test_a_failed_gate_next_to_a_missing_verdict_is_a_rejection(tmp_path: Path) -> None:
    result = outcome(tmp_path / "comparison.json", linear="failed", transformer="not-run")

    cause = assert_outcome(result, "rejected", REJECTED)
    assert cause.startswith("Quality gate: the linear Tagger")
    assert "transformer Tagger is missing or unreadable" in cause


def test_a_failed_ci_wins_over_a_missing_comparison(tmp_path: Path) -> None:
    result = outcome(tmp_path / "comparison.json", "--ci", "failure")

    cause = assert_outcome(result, "rejected", REJECTED)
    assert "the quality gates passed and the comparison has no verdict" in cause


def without_scores() -> dict[str, Any]:
    report = comparison_report(linear=0.4)
    del report["taggers"]["linear"]["candidate_micro_f1"]
    return report


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("not json", id="not JSON"),
        pytest.param("[]", id="not an object"),
        pytest.param(json.dumps({**comparison_report(), "schema_version": 2}), id="schema"),
        pytest.param(json.dumps({"schema_version": 1, "passed": False}), id="no Tagger"),
        pytest.param(json.dumps({**comparison_report(), "passed": None}), id="no verdict"),
        pytest.param(json.dumps({**comparison_report(), "passed": False}), id="contradiction"),
        pytest.param(json.dumps(without_scores()), id="no score"),
    ],
)
def test_a_malformed_comparison_file_is_an_error(tmp_path: Path, content: str) -> None:
    path = tmp_path / "comparison.json"
    path.write_text(content, encoding="utf-8")

    assert "Comparison: " in assert_outcome(outcome(path), "error", ERROR)


def test_an_unknown_ci_conclusion_is_a_bad_call_not_an_outcome(tmp_path: Path) -> None:
    result = outcome(write_comparison(tmp_path, comparison_report()), "--ci", "skipped")

    assert result.exit_code == BAD_CALL
    assert result.exit_code not in (PASSED, REJECTED, ERROR)
    assert not result.output.startswith(("passed", "rejected", "error"))


def test_the_outcome_and_its_causes_are_also_written_as_markdown(tmp_path: Path) -> None:
    markdown = tmp_path / "outcome.md"

    result = outcome(
        write_comparison(tmp_path, comparison_report()),
        "--markdown",
        str(markdown),
        linear="failed",
    )

    cause = assert_outcome(result, "rejected", REJECTED)
    text = markdown.read_text(encoding="utf-8")
    assert text.startswith("**Outcome: rejected**\n")
    assert f"- {cause.strip()}" in text
