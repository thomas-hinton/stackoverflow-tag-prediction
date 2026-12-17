"""Seam 3: `so-tagger next-version`, the version the pipeline releases next.

The pipeline only ever bumps MINOR; PATCH and MAJOR bumps stay manual, through CT.
"""

import pytest
from typer.testing import CliRunner, Result

from so_tagger.cli import app

runner = CliRunner()


def next_version(*args: str) -> Result:
    return runner.invoke(app, ["next-version", *args])


def test_the_next_version_bumps_the_minor_of_the_latest_release_and_resets_the_patch() -> None:
    result = next_version("v1.2.3")

    assert result.exit_code == 0, result.output
    assert result.stdout == "1.3.0\n"


def test_without_a_previous_release_the_first_version_is_0_1_0() -> None:
    result = next_version()

    assert result.exit_code == 0, result.output
    assert result.stdout == "0.1.0\n"


@pytest.mark.parametrize("tag", ["1.2.0", "v1.2", "v1.2.0-rc1", "latest", ""])
def test_a_malformed_release_tag_fails_clearly_without_printing_a_version(tag: str) -> None:
    result = next_version(tag)

    assert result.exit_code == 1
    assert result.stdout == ""
    assert f"Invalid Release tag '{tag}': expected vMAJOR.MINOR.PATCH" in result.stderr
