"""Seam 3: `so-tagger next-version`, the version the pipeline gives its Candidate."""

import pytest
from typer.testing import CliRunner

from so_tagger.cli import app

runner = CliRunner()


@pytest.mark.parametrize(
    ("latest", "expected"),
    [("v1.2.0", "1.3.0"), ("v1.2.7", "1.3.0"), ("v0.9.3", "0.10.0")],
)
def test_next_version_is_a_minor_bump_of_the_latest_release(latest: str, expected: str) -> None:
    result = runner.invoke(app, ["next-version", latest])

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{expected}\n"


def test_next_version_without_a_previous_release_is_the_first_minor_version() -> None:
    result = runner.invoke(app, ["next-version"])

    assert result.exit_code == 0, result.output
    assert result.stdout == "0.1.0\n"


@pytest.mark.parametrize("tag", ["1.2.0", "v1.2", "v01.2.0", "v1.2.0-rc1", "latest", ""])
def test_next_version_rejects_a_malformed_tag(tag: str) -> None:
    result = runner.invoke(app, ["next-version", tag])

    assert result.exit_code == 1
    assert result.stdout == ""
    assert f"Invalid Release tag '{tag}'" in result.stderr
