"""Seam 8: the demo API client, driven against the real API application.

The API is built with the session's fixture Linear tagger and wrapped in FastAPI's test client,
which has the same interface as the ``httpx.Client`` the page uses: the demo client talks to it
exactly as it talks to a real server.
"""

import socket
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from so_tagger.api import MAX_TITLE_LENGTH, create_app
from so_tagger.demo.client import (
    ApiUnreachable,
    Catalogue,
    DemoApiClient,
    HttpClient,
    HttpResponse,
    InvalidRequest,
    TaggerEntry,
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


class RecordingHttp:
    """Passes every request to ``http`` and records the JSON body each one carried."""

    def __init__(self, http: HttpClient) -> None:
        self._http = http
        self.bodies: list[Any] = []

    def request(self, method: str, url: str, *, json: Any | None = None) -> HttpResponse:
        self.bodies.append(json)
        return self._http.request(method, url, json=json)


def test_without_a_score_cutoff_each_tagger_applies_its_tuned_cutoff(
    released_linear_tagger: Tagger,
) -> None:
    http = RecordingHttp(TestClient(create_app({"linear": released_linear_tagger})))

    answer = DemoApiClient(http).suggest(TITLE, ["linear"])["linear"]

    assert isinstance(answer, TaggerSuggestions)
    assert answer.score_cutoff == pytest.approx(released_linear_tagger.score_cutoff)
    assert answer.tuned
    assert http.bodies == [{"title": TITLE, "tagger": "linear"}]


def test_a_chosen_score_cutoff_splits_the_top_tags_of_every_tagger_asked(
    released_linear_tagger: Tagger,
) -> None:
    http = RecordingHttp(TestClient(create_app({"linear": released_linear_tagger})))

    answers = DemoApiClient(http).suggest(TITLE, ["linear", "transformer"], score_cutoff=0.8)

    answer = answers["linear"]
    assert isinstance(answer, TaggerSuggestions)
    assert answer.score_cutoff == 0.8
    assert not answer.tuned
    assert all(s.score >= 0.8 for s in answer.suggestions)
    assert answer.below_cutoff
    assert all(s.score < 0.8 for s in answer.below_cutoff)
    top_tags = (*answer.suggestions, *answer.below_cutoff)
    assert {s.tag for s in top_tags} == set(FIXTURE_SUPPORTED_TAGS)
    scores = [s.score for s in top_tags]
    assert scores == sorted(scores, reverse=True)
    assert answers["transformer"] == TaggerNotAvailable("transformer")
    assert [body["score_cutoff"] for body in http.bodies] == [0.8, 0.8]


def test_a_score_cutoff_no_top_tag_reaches_leaves_every_top_tag_below_it(
    demo_client: DemoApiClient,
) -> None:
    answer = demo_client.suggest(TITLE, ["linear"], score_cutoff=1.0)["linear"]

    assert isinstance(answer, TaggerSuggestions)
    assert answer.suggestions == ()
    assert {s.tag for s in answer.below_cutoff} == set(FIXTURE_SUPPORTED_TAGS)


@pytest.mark.parametrize("score_cutoff", [-0.1, 1.5], ids=["below-0", "above-1"])
def test_a_score_cutoff_out_of_range_gets_a_readable_reason_for_every_tagger(
    demo_client: DemoApiClient, score_cutoff: float
) -> None:
    answers = demo_client.suggest(TITLE, ["linear", "transformer"], score_cutoff=score_cutoff)

    for tagger in ("linear", "transformer"):
        answer = answers[tagger]
        assert isinstance(answer, InvalidRequest)
        assert answer.reason == f"The Score cut-off must be between 0 and 1 (got {score_cutoff})."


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
        assert isinstance(answer, InvalidRequest)
        assert answer.reason.startswith(reason)
        assert "Value error" not in answer.reason


def test_a_tagger_not_loaded_is_not_available_while_the_other_still_answers(
    demo_client: DemoApiClient,
) -> None:
    answers = demo_client.suggest(TITLE, ["linear", "transformer"])

    assert isinstance(answers["linear"], TaggerSuggestions)
    assert answers["transformer"] == TaggerNotAvailable("transformer")


def test_the_catalogue_gives_every_tagger_with_its_name_description_and_version(
    demo_client: DemoApiClient,
) -> None:
    catalogue = demo_client.catalogue()

    assert isinstance(catalogue, Catalogue)
    linear, transformer = catalogue.taggers
    assert linear.kind == "linear"
    assert linear.name == "Linear tagger"
    assert "machine learning model" in linear.description
    assert linear.version == RELEASE_TAG
    assert transformer.kind == "transformer"
    assert transformer.name == "Transformer tagger"
    assert "deep learning model" in transformer.description
    assert transformer.version is None
    assert catalogue.not_available(["linear", "transformer"]) == {
        "transformer": TaggerNotAvailable("transformer")
    }


def test_the_catalogue_names_a_tagger_by_its_kind_when_it_does_not_list_it() -> None:
    catalogue = Catalogue((TaggerEntry("linear", "Linear tagger", "A model.", None),))

    assert catalogue.name("linear") == "Linear tagger"
    assert catalogue.name("other") == "other"
    assert catalogue.not_available(["other"]) == {"other": TaggerNotAvailable("other")}


def test_the_catalogue_still_answers_when_no_tagger_is_loaded() -> None:
    catalogue = DemoApiClient(TestClient(create_app({}))).catalogue()

    assert isinstance(catalogue, Catalogue)
    assert [(t.kind, t.version) for t in catalogue.taggers] == [
        ("linear", None),
        ("transformer", None),
    ]


def not_a_catalogue(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"taggers": [{"kind": "linear"}]}, request=request)


def test_an_answer_that_is_not_a_catalogue_is_reported_as_unreachable() -> None:
    http = httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(not_a_catalogue))

    with http:
        catalogue = DemoApiClient(http).catalogue()

    assert isinstance(catalogue, ApiUnreachable)
    assert "GET /taggers" in catalogue.reason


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

        catalogue = client.catalogue()
        answers = client.suggest(TITLE, ["linear", "transformer"])

    assert isinstance(catalogue, ApiUnreachable)
    assert catalogue.reason
    assert all(isinstance(answer, ApiUnreachable) for answer in answers.values())


def test_a_tagger_the_catalogue_reports_not_loaded_is_not_asked(
    released_linear_tagger: Tagger,
) -> None:
    asked: list[str] = []
    api = create_app({"linear": released_linear_tagger})

    @api.middleware("http")
    async def record(request, call_next):  # type: ignore[no-untyped-def]
        asked.append(request.url.path)
        return await call_next(request)

    client = DemoApiClient(TestClient(api))
    catalogue = client.catalogue()
    assert isinstance(catalogue, Catalogue)

    answers = client.suggest(TITLE, ["linear", "transformer"], catalogue)

    assert isinstance(answers["linear"], TaggerSuggestions)
    assert answers["transformer"] == TaggerNotAvailable("transformer")
    assert list(answers) == ["linear", "transformer"]
    assert asked == ["/taggers", "/suggest"]
