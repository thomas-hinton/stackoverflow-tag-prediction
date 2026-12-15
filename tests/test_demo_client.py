"""Seam 8: the demo API client, against the real API application in FastAPI's test client.

The Streamlit page only renders what this client returns, so every outcome a viewer can meet
is checked here: no Streamlit and no browser are involved.
"""

import socket

import httpx
import pytest
from fastapi.testclient import TestClient

from so_tagger.api import create_app
from so_tagger.demo.client import (
    ApiUnreachable,
    Health,
    InvalidTitle,
    SuggestionList,
    TaggerUnavailable,
    check_health,
    suggest,
)
from so_tagger.taggers import Tagger
from tests.conftest import FIXTURE_SUPPORTED_TAGS, RELEASE_TAG


@pytest.fixture
def api(released_linear_tagger: Tagger) -> TestClient:
    """The API serving only the released fixture Linear tagger, as on a light deployment."""
    return TestClient(create_app({"linear": released_linear_tagger}))


def closed_port_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def test_a_title_gets_the_ranked_suggestion_list_with_the_tagger_and_its_version(
    api: TestClient,
) -> None:
    result = suggest(api, "How do I parse JSON in Python?", "linear")

    assert isinstance(result, SuggestionList)
    assert result.tagger == "linear"
    assert result.version == RELEASE_TAG
    assert 1 <= len(result.suggestions) <= 5
    assert {s.tag for s in result.suggestions} <= set(FIXTURE_SUPPORTED_TAGS)
    scores = [s.score for s in result.suggestions]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= score <= 1.0 for score in scores)


@pytest.mark.parametrize(
    ("title", "reason"),
    [("   ", "must not be empty"), ("x" * 301, "at most 300 characters")],
)
def test_an_invalid_title_gets_a_readable_reason(api: TestClient, title: str, reason: str) -> None:
    result = suggest(api, title, "linear")

    assert isinstance(result, InvalidTitle)
    assert reason in result.reason
    assert not result.reason.startswith("Value error")


def test_a_tagger_that_is_not_loaded_is_unavailable(api: TestClient) -> None:
    result = suggest(api, "How do I parse JSON in Python?", "transformer")

    assert result == TaggerUnavailable(tagger="transformer")


def test_health_tells_which_taggers_are_loaded_and_their_version(api: TestClient) -> None:
    health = check_health(api)

    assert isinstance(health, Health)
    assert health.loaded("linear")
    assert health.version("linear") == RELEASE_TAG
    assert not health.loaded("transformer")
    assert health.version("transformer") is None


def test_health_still_answers_when_the_linear_tagger_is_not_loaded() -> None:
    # The API answers 503 on /health without the Linear tagger, but with a full body.
    health = check_health(TestClient(create_app({})))

    assert isinstance(health, Health)
    assert not health.loaded("linear")
    assert not health.loaded("transformer")


def test_an_unreachable_api_is_reported_by_suggest_and_health() -> None:
    base_url = closed_port_url()
    with httpx.Client(base_url=base_url, timeout=2.0) as client:
        assert suggest(client, "How do I parse JSON in Python?", "linear") == ApiUnreachable(
            base_url=base_url
        )
        assert check_health(client) == ApiUnreachable(base_url=base_url)


def test_an_api_that_does_not_answer_in_time_is_reported_as_maybe_waking_up() -> None:
    def never_answers(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("no answer", request=request)

    transport = httpx.MockTransport(never_answers)
    with httpx.Client(base_url="https://demo.example", transport=transport) as client:
        result = suggest(client, "How do I parse JSON in Python?", "linear")

    assert result == ApiUnreachable(base_url="https://demo.example", timed_out=True)
