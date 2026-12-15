"""Demo API client: every HTTP call of the demo, mapped to a result the page renders.

The client takes an HTTP client already pointed at the API (an ``httpx.Client`` in the page),
so tests hand it FastAPI's test client around the real application.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol

import httpx


class HttpResponse(Protocol):
    @property
    def status_code(self) -> int: ...

    def json(self) -> Any: ...


class HttpClient(Protocol):
    """What the demo needs from an HTTP client: ``httpx.Client`` and FastAPI's test client."""

    def request(self, method: str, url: str, *, json: Any | None = None) -> HttpResponse: ...


@dataclass(frozen=True, slots=True)
class Suggestion:
    tag: str
    score: float


@dataclass(frozen=True, slots=True)
class TaggerSuggestions:
    """The Suggestion list of one Tagger for the Title, with the Tagger and its served version.

    Suggestions are ranked by descending Score, as the API returns them.
    """

    tagger: str
    version: str
    suggestions: tuple[Suggestion, ...]


@dataclass(frozen=True, slots=True)
class InvalidTitle:
    """The API refused the Title (422); ``reason`` says why, in plain words."""

    reason: str


@dataclass(frozen=True, slots=True)
class TaggerNotAvailable:
    """The Tagger is not loaded on this deployment (503, or not loaded per ``/health``)."""

    tagger: str


@dataclass(frozen=True, slots=True)
class ApiStatus:
    """What ``GET /health`` reports: the served version of each known Tagger, None if not loaded."""

    versions: Mapping[str, str | None]

    def not_available(self, taggers: Sequence[str]) -> dict[str, TaggerNotAvailable]:
        """The requested Taggers that this deployment does not serve."""
        return {t: TaggerNotAvailable(t) for t in taggers if self.versions.get(t) is None}


@dataclass(frozen=True, slots=True)
class ApiUnreachable:
    """No usable answer: connection refused, timeout, or a proxy page while the API wakes up."""

    reason: str


Answer = TaggerSuggestions | InvalidTitle | TaggerNotAvailable | ApiUnreachable

REQUEST_TIMEOUT_SECONDS: Final = 60.0
"""Long enough for a free hosted service to wake up before it answers."""

_PYDANTIC_PREFIX = "Value error, "


class DemoApiClient:
    """Calls ``GET /health`` and ``POST /suggest``; never raises on a network or API failure."""

    def __init__(self, http: HttpClient) -> None:
        self._http = http

    @classmethod
    def connect(cls, base_url: str, timeout: float = REQUEST_TIMEOUT_SECONDS) -> "DemoApiClient":
        """A client of the API at ``base_url``."""
        return cls(httpx.Client(base_url=base_url, timeout=timeout))

    def health(self) -> ApiStatus | ApiUnreachable:
        """Which Taggers the API serves. A 503 still carries the status of every Tagger."""
        answer = self._call("GET", "/health")
        if isinstance(answer, ApiUnreachable):
            return answer
        _, body = answer
        try:
            return ApiStatus(
                {
                    str(kind): str(status["version"]) if status["loaded"] else None
                    for kind, status in body["taggers"].items()
                }
            )
        except (KeyError, TypeError, AttributeError):
            return ApiUnreachable("GET /health answered something that is not the API's status.")

    def suggest(
        self, title: str, taggers: Sequence[str], status: ApiStatus | None = None
    ) -> dict[str, Answer]:
        """The answer of each requested Tagger for ``title``, keyed by Tagger kind, in order.

        With the ``status`` read from ``health``, a Tagger it reports as not loaded is not
        asked: it is not available on this deployment.
        """
        skipped = status.not_available(taggers) if status is not None else {}
        return {
            tagger: skipped.get(tagger) or self._suggest_one(title, tagger) for tagger in taggers
        }

    def _suggest_one(self, title: str, tagger: str) -> Answer:
        answer = self._call("POST", "/suggest", json={"title": title, "tagger": tagger})
        if isinstance(answer, ApiUnreachable):
            return answer
        status_code, body = answer
        try:
            if status_code == httpx.codes.UNPROCESSABLE_ENTITY:
                return InvalidTitle(_validation_reason(body))
            if status_code == httpx.codes.SERVICE_UNAVAILABLE:
                return TaggerNotAvailable(tagger)
            if status_code == httpx.codes.OK:
                return TaggerSuggestions(
                    tagger=str(body["tagger"]),
                    version=str(body["version"]),
                    suggestions=tuple(
                        Suggestion(str(s["tag"]), float(s["score"])) for s in body["suggestions"]
                    ),
                )
        except (KeyError, IndexError, TypeError, ValueError):
            pass
        return ApiUnreachable(f"POST /suggest answered an unexpected status {status_code}.")

    def _call(
        self, method: str, path: str, json: Any | None = None
    ) -> tuple[int, Any] | ApiUnreachable:
        """The status code and JSON body of a request, or why there is none."""
        try:
            response = self._http.request(method, path, json=json)
        except httpx.TimeoutException:
            return ApiUnreachable(
                f"{method} {path} got no answer within the timeout: the API may be waking up."
            )
        except httpx.TransportError as error:
            return ApiUnreachable(f"{method} {path} could not reach the API ({error}).")
        try:
            return response.status_code, response.json()
        except ValueError:
            return ApiUnreachable(
                f"{method} {path} answered status {response.status_code} without the API's "
                "JSON body: the API may be waking up."
            )


def _validation_reason(body: Any) -> str:
    """The first validation message of a FastAPI 422 body, without Pydantic's prefix."""
    return str(body["detail"][0]["msg"]).removeprefix(_PYDANTIC_PREFIX)
