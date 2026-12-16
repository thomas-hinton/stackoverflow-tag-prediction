"""Seam 8: the demo API client, driven against the real API application.

The API is built with the session's fixture Linear tagger and wrapped in FastAPI's test client,
which has the same interface as the ``httpx.Client`` the page uses: the demo client talks to it
exactly as it talks to a real server.
"""

import socket
from collections.abc import Callable

import httpx
import pytest
from fastapi.testclient import TestClient

from so_tagger.api import MAX_TITLE_LENGTH, create_app
from so_tagger.demo.client import (
    ApiStatus,
    ApiUnreachable,
    DemoApiClient,
    InvalidTitle,
    TaggerNotAvailable,
    TaggerSuggestions,
)
from so_tagger.taggers import Tagger
from tests.conftest import FIXTURE_SUPPORTED_TAGS, RELEASE_TAG

TITLE = "How do I parse JSON in Python?"


@pytest.fixture(scope="module")
def demo_client(released_linear_tagger: Tagger) -> DemoApiClient:
    return DemoApiClient(TestClient(create_app({"linear": released_linear_tagger})))


def test_a_title_gets_the_suggestion_list_of_the_tagger_with_its_version(
    demo_client: DemoApiClient,
) -> None:
    answers = demo_client.suggest(TITLE, ["linear"])

    answer = answers["linear"]
    assert isinstance(answer, TaggerSuggestions)
    assert answer.tagger == "linear"
    assert answer.version == RELEASE_TAG
    assert 1 <= len(answer.suggestions) <= 5
    assert {s.tag for s in answer.suggestions} <= set(FIXTURE_SUPPORTED_TAGS)
    scores = [s.score for s in answer.suggestions]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= score <= 1.0 for score in scores)


@pytest.mark.parametrize(
    ("title", "reason"),
    [
        ("   ", "The Title must not be empty or only whitespace."),
        ("x" * (MAX_TITLE_LENGTH + 1), f"The Title must be at most {MAX_TITLE_LENGTH} characters"),
    ],
    ids=["blank", "too-long"],
)
def test_an_invalid_title_gets_a_readable_reason_for_every_tagger(
    demo_client: DemoApiClient, title: str, reason: str
) -> None:
    answers = demo_client.suggest(title, ["linear", "transformer"])

    for tagger in ("linear", "transformer"):
        answer = answers[tagger]
        assert isinstance(answer, InvalidTitle)
        assert answer.reason.startswith(reason)
        assert "Value error" not in answer.reason


def test_a_tagger_not_loaded_is_not_available_while_the_other_still_answers(
    demo_client: DemoApiClient,
) -> None:
    answers = demo_client.suggest(TITLE, ["linear", "transformer"])

    assert isinstance(answers["linear"], TaggerSuggestions)
    assert answers["transformer"] == TaggerNotAvailable("transformer")


def test_health_tells_which_taggers_are_loaded_and_their_version(
    demo_client: DemoApiClient,
) -> None:
    status = demo_client.health()

    assert isinstance(status, ApiStatus)
    assert status.versions == {"linear": RELEASE_TAG, "transformer": None}
    assert status.not_available(["linear", "transformer"]) == {
        "transformer": TaggerNotAvailable("transformer")
    }


def test_health_still_answers_when_the_default_tagger_is_not_loaded() -> None:
    status = DemoApiClient(TestClient(create_app({}))).health()

    assert status == ApiStatus({"linear": None, "transformer": None})


def closed_port_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def timing_out(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("timed out", request=request)


def waking_proxy(request: httpx.Request) -> httpx.Response:
    """What a hosting proxy answers while the service is still starting: no API body."""
    return httpx.Response(502, text="<html>Bad Gateway</html>", request=request)


UNREACHABLE: dict[str, Callable[[], httpx.Client]] = {
    "connection-refused": lambda: httpx.Client(base_url=closed_port_url(), timeout=5),
    "timeout": lambda: httpx.Client(
        base_url="http://api.test", transport=httpx.MockTransport(timing_out)
    ),
    "waking-proxy": lambda: httpx.Client(
        base_url="http://api.test", transport=httpx.MockTransport(waking_proxy)
    ),
}


@pytest.mark.parametrize("make_http", UNREACHABLE.values(), ids=UNREACHABLE.keys())
def test_an_unreachable_api_is_reported_without_raising(
    make_http: Callable[[], httpx.Client],
) -> None:
    with make_http() as http:
        client = DemoApiClient(http)

        status = client.health()
        answers = client.suggest(TITLE, ["linear", "transformer"])

    assert isinstance(status, ApiUnreachable)
    assert status.reason
    assert all(isinstance(answer, ApiUnreachable) for answer in answers.values())


def test_a_tagger_reported_not_loaded_by_health_is_not_asked(
    released_linear_tagger: Tagger,
) -> None:
    asked: list[str] = []
    api = create_app({"linear": released_linear_tagger})

    @api.middleware("http")
    async def record(request, call_next):  # type: ignore[no-untyped-def]
        asked.append(request.url.path)
        return await call_next(request)

    client = DemoApiClient(TestClient(api))
    status = client.health()
    assert isinstance(status, ApiStatus)

    answers = client.suggest(TITLE, ["linear", "transformer"], status)

    assert isinstance(answers["linear"], TaggerSuggestions)
    assert answers["transformer"] == TaggerNotAvailable("transformer")
    assert list(answers) == ["linear", "transformer"]
    assert asked == ["/health", "/suggest"]
