"""HTTP API: any client gets the Top tags of a Title from a loaded Tagger, split at a Score cut-off.

``create_app`` builds the application from a registry of already loaded Taggers, so tests
inject fixture Taggers without touching the disk. ``load_taggers`` builds that registry from
Tagger directories at startup; the ``serve`` CLI command wires both together.
"""

import json
import logging
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Final, Literal

from fastapi import Body, FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from so_tagger import __version__
from so_tagger.domain import Suggestion, TopTags
from so_tagger.suggestion_policy import TOP_TAGS
from so_tagger.taggers import DEV_VERSION, TAGGER_KINDS, Tagger, load_tagger
from so_tagger.taggers.base import METADATA_FILE

DEFAULT_TAGGER: Final = "linear"
MAX_TITLE_LENGTH = 300
"""Longest accepted Title, in characters after stripping. Real Titles are far shorter."""

TaggerKind = Literal["linear", "transformer"]
"""The known Tagger kinds; a test keeps it in sync with ``TAGGER_KINDS``."""

logger = logging.getLogger(__name__)

API_DESCRIPTION = f"""\
Suggests Tags for a StackOverflow Question from its Title.

`POST /suggest` returns the {TOP_TAGS} Top tags of a Title: the Supported tags with the highest
Scores, where a Score is the estimated probability that the Tag applies. They are split at a
Score cut-off: the Top tags whose Score reaches it are the `suggestions`, the others are
`below_cutoff`; both lists are ranked by descending Score. The caller may choose the Score
cut-off with `score_cutoff`; otherwise the Tagger's Tuned cut-off, tuned on the validation split
for the best micro-F1, applies. The `suggestions` may be empty.

`GET /health` tells which Taggers are loaded and which version of each is served.
"""


REQUEST_EXAMPLES: Final[dict[str, dict[str, Any]]] = {
    "linear": {
        "summary": "Linear tagger at its Tuned cut-off",
        "value": {"title": "How do I parse JSON in Python?", "tagger": "linear"},
    },
    "transformer": {
        "summary": "Transformer tagger at a chosen Score cut-off",
        "value": {
            "title": "How do I parse JSON in Python?",
            "tagger": "transformer",
            "score_cutoff": 0.8,
        },
    },
}
"""The request examples `/docs` offers: one per Tagger, one with a chosen Score cut-off."""


class SuggestRequest(BaseModel):
    """A Title to suggest Tags for, the Tagger to ask and, optionally, the Score cut-off."""

    model_config = ConfigDict(
        json_schema_extra={"examples": [example["value"] for example in REQUEST_EXAMPLES.values()]}
    )

    title: str = Field(
        description=(
            "Title of the StackOverflow Question. Leading and trailing whitespace is removed; "
            f"the rest must hold 1 to {MAX_TITLE_LENGTH} characters."
        ),
        json_schema_extra={"minLength": 1, "maxLength": MAX_TITLE_LENGTH},
    )
    tagger: TaggerKind = Field(
        default=DEFAULT_TAGGER,
        description=f"Tagger to ask: {' or '.join(TAGGER_KINDS)}. Defaults to {DEFAULT_TAGGER}.",
    )
    score_cutoff: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        strict=True,
        description=(
            "Minimum Score a Top tag needs to be a Suggestion, a number in [0, 1]. Omit it, or "
            "send null, for the Tagger's Tuned cut-off. 0 suggests every Top tag; 1 only those "
            "scored 1."
        ),
        examples=[0.8],
    )

    @field_validator("title")
    @classmethod
    def _stripped_title_of_valid_length(cls, title: str) -> str:
        stripped = title.strip()
        if not stripped:
            raise ValueError("The Title must not be empty or only whitespace.")
        if len(stripped) > MAX_TITLE_LENGTH:
            raise ValueError(
                f"The Title must be at most {MAX_TITLE_LENGTH} characters long "
                f"(got {len(stripped)})."
            )
        return stripped


class SuggestionModel(BaseModel):
    """A Top tag of the Title: a Supported tag with its Score."""

    tag: str = Field(description="A Supported tag.", examples=["python"])
    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Estimated probability that the Tag applies to the Title, in [0, 1].",
        examples=[0.97],
    )


class SuggestResponse(BaseModel):
    """The Top tags of one Title split at the Score cut-off applied, and the Tagger that answered.

    The two lists are disjoint; together they are the Top tags: five, or every Supported tag
    when the Tagger has fewer.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "tagger": "linear",
                    "version": "v1.3.0",
                    "score_cutoff": 0.45,
                    "suggestions": [
                        {"tag": "python", "score": 0.9998},
                        {"tag": "json", "score": 0.9903},
                    ],
                    "below_cutoff": [
                        {"tag": "xml", "score": 0.4253},
                        {"tag": "html", "score": 0.1602},
                        {"tag": "iphone", "score": 0.1024},
                    ],
                }
            ]
        }
    )

    tagger: TaggerKind = Field(description="Tagger that produced the Suggestions.")
    version: str = Field(
        description=(
            "Version of the Tagger that answered: the Release tag it was packaged for, "
            f"or '{DEV_VERSION}' outside a Release."
        )
    )
    score_cutoff: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Score cut-off applied: the one the request chose, or the Tagger's Tuned cut-off."
        ),
    )
    suggestions: list[SuggestionModel] = Field(
        max_length=TOP_TAGS,
        description=(
            "The Suggestion list: the Top tags whose Score reaches `score_cutoff`, ranked by "
            "descending Score, ties broken by Tag name. May be empty."
        ),
    )
    below_cutoff: list[SuggestionModel] = Field(
        max_length=TOP_TAGS,
        description=(
            "The Top tags whose Score is below `score_cutoff`, ranked the same way. May be empty."
        ),
    )

    @classmethod
    def of(cls, tagger: Tagger, answer: TopTags) -> "SuggestResponse":
        """The answer of ``tagger`` for one Title; ``so-tagger suggest --json`` prints it too."""
        return cls(
            tagger=tagger.kind,  # type: ignore[arg-type]  # validated against TaggerKind
            version=tagger.metadata.version,
            score_cutoff=answer.score_cutoff,
            suggestions=_top_tag_models(answer.suggestions),
            below_cutoff=_top_tag_models(answer.below_cutoff),
        )


class TaggerStatus(BaseModel):
    """Whether one Tagger kind is loaded, and what it serves."""

    loaded: bool = Field(description="Whether this Tagger answers `POST /suggest`.")
    version: str | None = Field(
        description=(
            f"Version of the loaded Tagger: its Release tag, or '{DEV_VERSION}' outside a "
            "Release; null when not loaded."
        )
    )
    n_supported_tags: int = Field(
        ge=0, description="Number of Supported tags the Tagger can suggest; 0 when not loaded."
    )


class HealthResponse(BaseModel):
    """Service status: which Taggers are loaded."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "status": "ok",
                    "taggers": {
                        "linear": {"loaded": True, "version": "v0.3.0", "n_supported_tags": 86},
                        "transformer": {
                            "loaded": True,
                            "version": "v0.3.0",
                            "n_supported_tags": 86,
                        },
                    },
                }
            ]
        }
    )

    status: Literal["ok", "unavailable"] = Field(
        description=f"'ok' when the default Tagger ({DEFAULT_TAGGER}) is loaded."
    )
    taggers: dict[str, TaggerStatus] = Field(description="Status of every known Tagger kind.")


class ErrorResponse(BaseModel):
    detail: str = Field(description="What went wrong.")


def create_app(taggers: Mapping[str, Tagger]) -> FastAPI:
    """Build the API around already loaded Taggers, keyed by Tagger kind.

    A known kind missing from ``taggers`` is reported as not loaded: requests for it get a
    503. Each Tagger reports its own version, read from its metadata: the Release tag it was
    packaged for, or ``dev``.
    """
    unknown = set(taggers) - set(TAGGER_KINDS)
    if unknown:
        raise ValueError(f"Unknown Tagger kinds: {', '.join(sorted(unknown))}.")
    for kind, tagger in taggers.items():
        if tagger.kind != kind:
            raise ValueError(f"The Tagger registered as '{kind}' is a '{tagger.kind}' Tagger.")

    app = FastAPI(
        title="StackOverflow Tag Suggestion API",
        version=__version__,
        description=API_DESCRIPTION,
    )

    @app.post(
        "/suggest",
        response_model=SuggestResponse,
        summary="Suggest Tags for a Title",
        responses={
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": ErrorResponse,
                "description": "The requested Tagger is known but not loaded on this server.",
            }
        },
    )
    def suggest(
        request: Annotated[SuggestRequest, Body(openapi_examples=REQUEST_EXAMPLES)],
    ) -> SuggestResponse:
        """Return the Top tags of a Title from the requested Tagger, split at the Score cut-off."""
        start = time.perf_counter()
        tagger = taggers.get(request.tagger)
        if tagger is None:
            _log_request(request, start)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"The {request.tagger} Tagger is not loaded on this server.",
            )
        answer = tagger.suggest(request.title, request.score_cutoff)
        _log_request(
            request, start, tagger.metadata.version, answer.score_cutoff, len(answer.suggestions)
        )
        return SuggestResponse.of(tagger, answer)

    @app.get(
        "/health",
        response_model=HealthResponse,
        summary="Report which Taggers are loaded",
        responses={
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": HealthResponse,
                "description": f"The default Tagger ({DEFAULT_TAGGER}) is not loaded.",
            }
        },
    )
    def health() -> JSONResponse:
        """Status of every known Tagger kind; 503 when the default Tagger is not loaded."""
        healthy = DEFAULT_TAGGER in taggers
        body = HealthResponse(
            status="ok" if healthy else "unavailable",
            taggers={kind: _tagger_status(taggers.get(kind)) for kind in TAGGER_KINDS},
        )
        return JSONResponse(
            body.model_dump(),
            status_code=status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    return app


def _tagger_status(tagger: Tagger | None) -> TaggerStatus:
    if tagger is None:
        return TaggerStatus(loaded=False, version=None, n_supported_tags=0)
    return TaggerStatus(
        loaded=True, version=tagger.metadata.version, n_supported_tags=len(tagger.supported_tags)
    )


def _top_tag_models(suggestions: tuple[Suggestion, ...]) -> list[SuggestionModel]:
    return [SuggestionModel(tag=s.tag, score=s.score) for s in suggestions]


def _log_request(
    request: SuggestRequest,
    start: float,
    version: str | None = None,
    score_cutoff: float | None = None,
    n_suggestions: int | None = None,
) -> None:
    """One structured line per request, with the latency of the Tagger that answered.

    It records the Score cut-off applied and whether it was the Tuned cut-off or the caller's
    choice. A Tagger that is not loaded applies none: a chosen Score cut-off is still recorded,
    otherwise both fields are null.
    The Title itself is only logged at debug level.
    """
    fields = {
        "event": "suggest",
        "tagger": request.tagger,
        "version": version,
        "title_length": len(request.title),
        "score_cutoff": request.score_cutoff if score_cutoff is None else score_cutoff,
        "score_cutoff_origin": (
            "chosen"
            if request.score_cutoff is not None
            else "tuned"
            if score_cutoff is not None
            else None
        ),
        "n_suggestions": n_suggestions,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }
    logger.info(json.dumps(fields))
    logger.debug("Title: %s", request.title)


def load_taggers(directories: Mapping[str, Path]) -> dict[str, Tagger]:
    """Load the Tagger saved in each directory, keyed by Tagger kind.

    A directory without a saved Tagger means that kind is not loaded: it is skipped with a
    warning instead of stopping the service. A directory holding a broken Tagger, or one of
    another kind, still raises ``TaggerError``.
    """
    loaded: dict[str, Tagger] = {}
    for kind, directory in directories.items():
        if not (directory / METADATA_FILE).is_file():
            logger.warning("No %s Tagger in %s: it is not loaded.", kind, directory)
            continue
        loaded[kind] = load_tagger(directory, kind=kind)
        logger.info("Loaded the %s Tagger from %s.", kind, directory)
    return loaded
