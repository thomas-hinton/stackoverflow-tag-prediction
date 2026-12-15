"""The Streamlit demo UI: a thin client of the HTTP API that never loads a Tagger itself.

``client`` holds every HTTP call; ``page`` is the Streamlit script that renders the answers.
This module imports neither Streamlit nor httpx, so the CLI can start the demo, or explain how
to install it, without the `demo` extra.
"""

import sys
from pathlib import Path
from typing import Final

API_URL_ENV: Final = "SO_TAGGER_API_URL"
"""Environment variable holding the base URL of the API the demo calls."""

DEFAULT_API_URL: Final = "http://127.0.0.1:8000"
DEFAULT_PORT: Final = 8501
HEALTH_PATH: Final = "/_stcore/health"
"""Streamlit's own health endpoint: 200 once the demo server is up."""

INSTALL_HINT: Final = "uv sync --extra demo"
PAGE: Final = Path(__file__).resolve().with_name("page.py")


def streamlit_command(host: str, port: int) -> list[str]:
    """The command that serves the demo page with Streamlit, headless, on ``host:port``."""
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(PAGE),
        f"--server.address={host}",
        f"--server.port={port}",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        "--global.developmentMode=false",
        # The page's constant docstrings are documentation, not content to display.
        "--runner.magicEnabled=false",
        "--client.toolbarMode=viewer",
        "--server.fileWatcherType=none",
    ]
