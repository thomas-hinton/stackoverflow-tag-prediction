"""Seam 9: the `so-tagger demo` command, driven through the CLI.

The command replaces its own process with Streamlit's server: the tests stop at that boundary.
"""

import os
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from so_tagger.cli import app

runner = CliRunner()


@pytest.mark.parametrize("module", ["streamlit", "httpx"])
def test_without_the_demo_extra_it_prints_an_installation_hint_and_fails(
    monkeypatch: pytest.MonkeyPatch, module: str
) -> None:
    monkeypatch.setitem(sys.modules, module, None)  # makes `import <module>` fail

    result = runner.invoke(app, ["demo"])

    assert result.exit_code == 1
    assert "uv sync --extra demo" in result.output
    assert "Traceback" not in result.output


class Exec:
    """Stands in for ``os.execve``: records the program it would have become."""

    def __init__(self) -> None:
        self.argv: list[str] = []
        self.env: dict[str, str] = {}

    def __call__(self, path: str, argv: list[str], env: dict[str, str]) -> None:
        self.argv, self.env = argv, env


def test_it_starts_the_streamlit_page_against_the_api_given_by_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = Exec()
    monkeypatch.setattr(os, "execve", started)

    result = runner.invoke(app, ["demo", "--api-url", "http://api.test:8000", "--port", "8600"])

    assert result.exit_code == 0, result.output
    assert started.argv[1:4] == ["-m", "streamlit", "run"]
    assert Path(started.argv[4]).name == "page.py" and Path(started.argv[4]).is_file()
    assert "--server.port=8600" in started.argv
    assert started.env["SO_TAGGER_API_URL"] == "http://api.test:8000"


def test_the_api_url_defaults_to_the_environment_then_to_the_local_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = Exec()
    monkeypatch.setattr(os, "execve", started)

    monkeypatch.delenv("SO_TAGGER_API_URL", raising=False)
    runner.invoke(app, ["demo"])
    assert started.env["SO_TAGGER_API_URL"] == "http://127.0.0.1:8000"

    monkeypatch.setenv("SO_TAGGER_API_URL", "http://api:8000")
    runner.invoke(app, ["demo"])
    assert started.env["SO_TAGGER_API_URL"] == "http://api:8000"
