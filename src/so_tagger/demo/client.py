"""Demo API client: every HTTP call of the demo, mapped to a result the page renders.

The client takes an HTTP client already pointed at the API (an ``httpx.Client`` in the page),
so tests hand it FastAPI's test client around the real application.
"""

from collections.abc import Sequence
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
class TopTag:
    """A Top tag with its Score; a Suggestion when its Score reaches the Score cut-off."""

    tag: str
    score: float


@dataclass(frozen=True, slots=True)
class TaggerTopTags:
    """The Top tags of one Tagger for the Title, split at the Score cut-off the API applied.

    ``tuned`` tells whether that Score cut-off is the Tagger's Tuned cut-off, which applies when
    the request chooses none. The Suggestions reach it, the Top tags in ``below_cutoff`` do
    not; both are ranked by descending Score, as the API returns them.
    """

    tagger: str
    version: str
    score_cutoff: float
    tuned: bool
    suggestions: tuple[TopTag, ...]
    below_cutoff: tuple[TopTag, ...]


@dataclass(frozen=True, slots=True)
class InvalidRequest:
    """The API refused the Title or the Score cut-off (422); ``reason`` says why, in plain words."""

    reason: str


@dataclass(frozen=True, slots=True)
class TaggerNotAvailable:
    """The Tagger is not loaded on this deployment (503, or not loaded per ``/taggers``)."""

    tagger: str


@dataclass(frozen=True, slots=True)
class TaggerEntry:
    """One Tagger of the catalogue: its kind, display name, what it is, and its served version.

    ``version`` is None when the Tagger is not loaded on this deployment.
    """

    kind: str
    name: str
    description: str
    version: str | None


@dataclass(frozen=True, slots=True)
class Catalogue:
    """What ``GET /taggers`` reports: every known Tagger, loaded or not, in the API's order."""

    taggers: tuple[TaggerEntry, ...]

    def name(self, kind: str) -> str:
        """The display name of the Tagger ``kind``, or the kind itself if the catalogue lacks it."""
        entry = self._by_kind.get(kind)
        return entry.name if entry is not None else kind

    def not_available(self, kinds: Sequence[str]) -> dict[str, TaggerNotAvailable]:
        """The requested Taggers that this deployment does not serve."""
        return {
            kind: TaggerNotAvailable(kind)
            for kind in kinds
            if (entry := self._by_kind.get(kind)) is None or entry.version is None
        }

    @property
    def _by_kind(self) -> dict[str, TaggerEntry]:
        return {entry.kind: entry for entry in self.taggers}


@dataclass(frozen=True, slots=True)
class ApiUnreachable:
    """No usable answer: connection refused, timeout, or a proxy page while the API wakes up."""

    reason: str


Answer = TaggerTopTags | InvalidRequest | TaggerNotAvailable | ApiUnreachable

REQUEST_TIMEOUT_SECONDS: Final = 60.0
"""Long enough for a free hosted service to wake up before it answers."""

_PYDANTIC_PREFIX = "Value error, "


class DemoApiClient:
    """Calls ``GET /taggers`` and ``POST /suggest``; never raises on a network or API failure."""

    def __init__(self, http: HttpClient) -> None:
        self._http = http

    @classmethod
    def connect(cls, base_url: str, timeout: float = REQUEST_TIMEOUT_SECONDS) -> "DemoApiClient":
        """A client of the API at ``base_url``."""
        return cls(httpx.Client(base_url=base_url, timeout=timeout))

    def catalogue(self) -> Catalogue | ApiUnreachable:
        """Every Tagger the API knows, with its name, description and served version."""
        answer = self._call("GET", "/taggers")
        if isinstance(answer, ApiUnreachable):
            return answer
        status_code, body = answer
        try:
            if status_code == httpx.codes.OK:
                return Catalogue(
                    tuple(
                        TaggerEntry(
                            kind=str(entry["kind"]),
                            name=str(entry["name"]),
                            description=str(entry["description"]),
                            version=str(entry["version"]) if entry["loaded"] else None,
                        )
                        for entry in body["taggers"]
                    )
                )
        except (KeyError, TypeError):
            pass
        return ApiUnreachable(
            f"GET /taggers answered status {status_code} without the API's catalogue."
        )

    def suggest(
        self,
        title: str,
        taggers: Sequence[str],
        catalogue: Catalogue | None = None,
        score_cutoff: float | None = None,
    ) -> dict[str, Answer]:
        """The answer of each requested Tagger for ``title``, keyed by Tagger kind, in order.

        Every Tagger asked applies ``score_cutoff``, or its own Tuned cut-off when it is None.
        Given the Tagger catalogue the API returned, a Tagger it reports as not loaded is not
        asked: it is not available on this deployment.
        """
        skipped = catalogue.not_available(taggers) if catalogue is not None else {}
        return {
            tagger: skipped.get(tagger) or self._suggest_one(title, tagger, score_cutoff)
            for tagger in taggers
        }

    def _suggest_one(self, title: str, tagger: str, score_cutoff: float | None) -> Answer:
        request: dict[str, Any] = {"title": title, "tagger": tagger}
        if score_cutoff is not None:
            request["score_cutoff"] = score_cutoff
        answer = self._call("POST", "/suggest", json=request)
        if isinstance(answer, ApiUnreachable):
            return answer
        status_code, body = answer
        try:
            if status_code == httpx.codes.UNPROCESSABLE_ENTITY:
                return InvalidRequest(_validation_reason(body))
            if status_code == httpx.codes.SERVICE_UNAVAILABLE:
                return TaggerNotAvailable(tagger)
            if status_code == httpx.codes.OK:
                return TaggerTopTags(
                    tagger=str(body["tagger"]),
                    version=str(body["version"]),
                    score_cutoff=float(body["score_cutoff"]),
                    tuned=score_cutoff is None,
                    suggestions=_top_tags(body["suggestions"]),
                    below_cutoff=_top_tags(body["below_cutoff"]),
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


def _top_tags(entries: Any) -> tuple[TopTag, ...]:
    """The Top tags of a `POST /suggest` list of ``{"tag", "score"}`` entries."""
    return tuple(TopTag(str(e["tag"]), float(e["score"])) for e in entries)


def _validation_reason(body: Any) -> str:
    """The first validation error of a FastAPI 422 body, in plain words.

    A Score cut-off out of range is stated with the value sent; any other error, such as an
    invalid Title, is Pydantic's message without its prefix.
    """
    error = body["detail"][0]
    if error["loc"][-1] == "score_cutoff":
        return f"The Score cut-off must be between 0 and 1 (got {error['input']})."
    return str(error["msg"]).removeprefix(_PYDANTIC_PREFIX)
