"""Seam 9: the `so-tagger demo` command, driven through the CLI, without starting Streamlit."""

import sys

import pytest
from typer.testing import CliRunner

from so_tagger.cli import app

runner = CliRunner()


def test_without_the_demo_extra_demo_prints_an_installation_hint_and_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A None entry in sys.modules makes `import streamlit` raise ModuleNotFoundError.
    monkeypatch.setitem(sys.modules, "streamlit", None)

    result = runner.invoke(app, ["demo"])

    assert result.exit_code == 1
    assert "uv sync --extra demo" in result.output
    assert "Traceback" not in result.output
