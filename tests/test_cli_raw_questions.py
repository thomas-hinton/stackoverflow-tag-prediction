"""Seam 3: `so-tagger raw-questions`, the size of the raw dataset quoted in the pipeline's docs."""

from pathlib import Path

from typer.testing import CliRunner

from so_tagger.cli import app
from tests.conftest import FIXTURE_DATASET

runner = CliRunner()


def test_raw_questions_prints_only_the_number_of_questions_not_of_rows() -> None:
    # The fixture has 84 rows, one per (Question, Tag) pair, for 73 Questions.
    result = runner.invoke(app, ["raw-questions", "--raw", str(FIXTURE_DATASET)])

    assert result.exit_code == 0, result.output
    assert result.stdout == "73\n"


def test_raw_questions_fails_on_a_missing_raw_dataset(tmp_path: Path) -> None:
    missing = tmp_path / "missing.csv"

    result = runner.invoke(app, ["raw-questions", "--raw", str(missing)])

    assert result.exit_code == 1
    assert result.stdout == ""
    assert f"Raw dataset not found: {missing}" in result.stderr
