"""Start the Streamlit server on the demo page, pointed at an API base URL.

Streamlit runs its own server from a script file: ``so-tagger demo`` replaces itself with it
(so that it gets the signals of ``docker stop`` and Ctrl+C directly), and ``docs-screenshots``
starts it as a child process on a free port and stops it after its captures.
"""

import os
import sys
from pathlib import Path
from typing import Final, NoReturn

from so_tagger.demo.client import API_URL_ENV

PAGE: Final = Path(__file__).resolve().parent / "page.py"
HEALTH_PATH: Final = "/_stcore/health"
"""Streamlit's own health endpoint: 200 once the server is ready."""


def demo_command(*, host: str, port: int, headless: bool) -> list[str]:
    """The command line that serves the demo page on ``host:port``."""
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(PAGE),
        f"--server.address={host}",
        f"--server.port={port}",
        f"--server.headless={str(headless).lower()}",
        "--browser.gatherUsageStats=false",
        "--client.toolbarMode=minimal",
    ]


def demo_environment(api_url: str) -> dict[str, str]:
    """The current environment, with the API base URL the page reads."""
    return {**os.environ, API_URL_ENV: api_url}


def run_demo(api_url: str, *, host: str, port: int, headless: bool) -> NoReturn:
    """Replace the current process with the Streamlit server of the demo."""
    command = demo_command(host=host, port=port, headless=headless)
    os.execve(command[0], command, demo_environment(api_url))
