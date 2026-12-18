"""Seam 7: `scripts/demo_api.sh`, the live demo of the local API, run as the presenter runs it.

The script runs in a subprocess against the API served on a free local port (so never the
default port) with fixture Taggers, or against a port nobody listens on.
"""

import socket
import subprocess
from pathlib import Path

from so_tagger.api import create_app
from so_tagger.screenshots.server import running_server
from so_tagger.taggers import Tagger
from tests.conftest import RELEASE_TAG

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "demo_api.sh"


def run_demo(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(SCRIPT), *args], capture_output=True, text=True, timeout=60, check=False
    )


def closed_port_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def test_an_unreachable_api_gets_one_clear_message_and_a_failing_exit() -> None:
    base_url = closed_port_url()

    result = run_demo(base_url)

    assert result.returncode != 0
    output = result.stdout + result.stderr
    assert f"The API is unreachable at {base_url}" in output
    assert "docker compose up" in output
    assert "Traceback" not in output
    assert "curl:" not in output
    assert "===" not in output  # no heading before the message: it is the only output


def test_with_only_the_linear_tagger_the_transformer_is_not_loaded_and_the_demo_completes(
    linear_tagger: Tagger,
) -> None:
    with running_server(create_app({"linear": linear_tagger})) as base_url:
        result = run_demo(base_url)

    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "GET /health" in out
    assert '    "linear": {\n' in out  # indented JSON, readable on a projected screen
    assert out.count("POST /suggest with the linear tagger at its Tuned cut-off") == 3
    assert out.count("POST /suggest with the linear tagger at Score cut-off 0.2") == 1
    assert out.count('"tagger": "linear"') == 4
    assert out.count('"score_cutoff": 0.2,') == 1
    assert out.count("POST /suggest with the transformer tagger") == 4
    assert out.count("The transformer tagger is not loaded") == 4
    assert "How do I parse JSON in Python?" in out
    assert out.index("GET /health") < out.index("POST /suggest")


def test_with_both_released_taggers_each_answers_at_both_cutoffs_with_its_version(
    released_linear_tagger: Tagger, released_transformer_tagger: Tagger
) -> None:
    app = create_app({"linear": released_linear_tagger, "transformer": released_transformer_tagger})
    with running_server(app) as base_url:
        result = run_demo(base_url)

    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "not loaded" not in out
    assert out.count('"loaded": true') == 2
    for tagger in ("linear", "transformer"):
        assert out.count(f'"tagger": "{tagger}"') == 4
        assert out.count(f"POST /suggest with the {tagger} tagger at its Tuned cut-off") == 3
        assert out.count(f"POST /suggest with the {tagger} tagger at Score cut-off 0.2") == 1
    assert out.count(f'"version": "{RELEASE_TAG}"') == 2 + 8  # /health, then every answer
    assert out.count('"score_cutoff": 0.2,') == 2
    assert out.count('"suggestions": [') == 8
    assert out.count('"below_cutoff": [') == 8


def test_without_any_tagger_health_says_the_linear_tagger_is_missing_and_the_demo_completes() -> (
    None
):
    # GET /health answers 503 here, so wait on /docs instead.
    with running_server(create_app({}), health_path="/docs") as base_url:
        result = run_demo(base_url)

    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "GET /health answered 503: the linear tagger is not loaded" in out
    assert out.count("tagger is not loaded on this server (503)") == 8
