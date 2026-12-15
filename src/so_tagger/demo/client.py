"""The demo API client: every call the demo makes to the HTTP API, and what it can lead to.

The demo calls only ``GET /health`` and ``POST /suggest``. Each function takes an HTTP client
already pointed at the API base URL: an ``httpx.Client`` in the demo, FastAPI's test client in
the tests (built on ``httpx2``, hence the structural ``HttpClient`` type). Each maps every
outcome to a small result type the page renders: never an exception, never a stack
trace.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Protocol

import httpx

API_URL_ENV: Final = "SO_TAGGER_API_URL"
"""Environment variable holding the base URL of the API the demo calls."""

DEFAULT_API_URL: Final = "http://127.0.0.1:8000"

REQUEST_TIMEOUT_SECONDS: Final = 60.0
"""Long enough for a free hosted API to wake up before answering its first request."""

_VALUE_ERROR_PREFIX = "Value error, "


class HttpResponse(Protocol):
    @property
    def status_code(self) -> int: ...

    def json(self) -> Any: ...


class HttpClient(Protocol):
    """What the demo needs of an HTTP client: ``httpx.Client`` and FastAPI's test client fit."""

    @property
    def base_url(self) -> object: ...

    def get(self, url: str) -> HttpResponse: ...

    def post(self, url: str, *, json: Any) -> HttpResponse: ...


@dataclass(frozen=True, slots=True)
class Suggestion:
    tag: str
    score: float


@dataclass(frozen=True, slots=True)
class SuggestionList:
    """The ranked Suggestions of one Tagger for a Title, and the version that answered."""

    tagger: str
    version: str
    suggestions: tuple[Suggestion, ...]


@dataclass(frozen=True, slots=True)
class InvalidTitle:
    """The API rejected the Title (422), for the readable ``reason``."""

    reason: str


@dataclass(frozen=True, slots=True)
class TaggerUnavailable:
    """The Tagger is not loaded on this deployment (503)."""

    tagger: str


@dataclass(frozen=True, slots=True)
class ApiUnreachable:
    """The API did not answer: it is not running, or still waking up when ``timed_out``."""

    base_url: str
    timed_out: bool = False


@dataclass(frozen=True, slots=True)
class UnexpectedAnswer:
    """The API answered something the demo does not expect, such as a 500."""

    status_code: int


SuggestResult = (
    SuggestionList | InvalidTitle | TaggerUnavailable | ApiUnreachable | UnexpectedAnswer
)


@dataclass(frozen=True, slots=True)
class Health:
    """Which Taggers the API has loaded, and the version each one serves."""

    versions: Mapping[str, str | None]
    """Version of each known Tagger kind; ``None`` when that Tagger is not loaded."""

    def loaded(self, tagger: str) -> bool:
        return self.versions.get(tagger) is not None

    def version(self, tagger: str) -> str | None:
        return self.versions.get(tagger)


HealthResult = Health | ApiUnreachable | UnexpectedAnswer


def api_client(base_url: str) -> httpx.Client:
    """An HTTP client for the API at ``base_url``, with the demo's long timeout."""
    return httpx.Client(base_url=base_url, timeout=REQUEST_TIMEOUT_SECONDS)


def check_health(client: HttpClient) -> HealthResult:
    """Ask ``GET /health`` which Taggers are loaded.

    The API answers 503 when the Linear tagger is missing, with the same body: both statuses
    are a valid answer.
    """
    try:
        response = client.get("/health")
    except httpx.TransportError as error:
        return _unreachable(client, error)
    if response.status_code not in (200, 503):
        return UnexpectedAnswer(response.status_code)
    taggers: Mapping[str, Any] = response.json().get("taggers", {})
    return Health(
        versions={
            kind: status.get("version") if status.get("loaded") else None
            for kind, status in taggers.items()
        }
    )


def suggest(client: HttpClient, title: str, tagger: str) -> SuggestResult:
    """Ask ``POST /suggest`` for the Suggestion list of ``tagger`` for ``title``."""
    try:
        response = client.post("/suggest", json={"title": title, "tagger": tagger})
    except httpx.TransportError as error:
        return _unreachable(client, error)
    if response.status_code == 200:
        body = response.json()
        return SuggestionList(
            tagger=body["tagger"],
            version=body["version"],
            suggestions=tuple(Suggestion(s["tag"], s["score"]) for s in body["suggestions"]),
        )
    if response.status_code == 422:
        return InvalidTitle(_validation_reason(response))
    if response.status_code == 503:
        return TaggerUnavailable(tagger)
    return UnexpectedAnswer(response.status_code)


def _unreachable(client: HttpClient, error: httpx.TransportError) -> ApiUnreachable:
    return ApiUnreachable(
        base_url=str(client.base_url).rstrip("/"),
        timed_out=isinstance(error, httpx.TimeoutException),
    )


def _validation_reason(response: HttpResponse) -> str:
    """The first validation message of a 422 answer, without pydantic's prefix."""
    detail = response.json().get("detail")
    if isinstance(detail, list) and detail and isinstance(detail[0], dict):
        message = str(detail[0].get("msg", ""))
        return message.removeprefix(_VALUE_ERROR_PREFIX)
    return "The API rejected the Title."
