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
from typing import Annotated, Any, Final, Literal, NamedTuple, get_args

from fastapi import Body, FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from so_tagger import __version__
from so_tagger.domain import Suggestion, TopTags
from so_tagger.suggestion_policy import N_TOP_TAGS
from so_tagger.taggers import DEV_VERSION, TAGGER_KINDS, Tagger, load_tagger
from so_tagger.taggers.base import METADATA_FILE

DEFAULT_TAGGER: Final = "linear"
MAX_TITLE_LENGTH = 300
"""Longest accepted Title, in characters after stripping. Real Titles are far shorter."""

TaggerKind = Literal["linear", "transformer"]
"""The known Tagger kinds; a test keeps it in sync with ``TAGGER_KINDS``."""
ScoreCutoffOrigin = Literal["tuned", "chosen"]
"""Whether the Score cut-off applied is the Tagger's Tuned cut-off or the caller's choice."""

logger = logging.getLogger(__name__)

API_DESCRIPTION = f"""\
Suggests Tags for a StackOverflow Question from its Title.

`POST /suggest` returns the Top tags of a Title: the {N_TOP_TAGS} Supported tags with the highest
Scores, where a Score is the estimated probability that the Tag applies. They are split at the
Score cut-off of the request: those whose Score reaches it are the Suggestions, the others are
listed below the cut-off. The caller may choose the Score cut-off, in [0, 1]; otherwise the
Tagger's Tuned cut-off, tuned on the validation split for the best micro-F1, applies. No
Suggestion is forced, so the Suggestion list may be empty.

`GET /taggers` is the catalogue of the Taggers: for every known kind, its name, what it is,
whether it is loaded and, when it is, its version, its Tuned cut-off and its number of
Supported tags.

`GET /health` tells which Taggers are loaded and which version of each is served.
"""


class TaggerAbout(NamedTuple):
    """How the API presents one Tagger kind: its display name and what it is."""

    name: str
    description: str


TAGGER_ABOUT: Final[dict[str, TaggerAbout]] = {
    "linear": TaggerAbout(
        "Linear tagger",
        "TF-IDF and one-vs-rest logistic regression: the assignment's machine learning model.",
    ),
    "transformer": TaggerAbout(
        "Transformer tagger", "Fine-tuned DistilBERT: the assignment's deep learning model."
    ),
}
"""The name and description of every Tagger kind; they belong to the API, not to the Tagger
archive. A test keeps its keys in sync with ``TAGGER_KINDS``."""


class SuggestRequest(BaseModel):
    """A Title to suggest Tags for, the Tagger to ask and, optionally, the Score cut-off."""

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
            "Minimum Score, in [0, 1], a Top tag needs to become a Suggestion. Omitted or null, "
            "the Tagger's Tuned cut-off applies."
        ),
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
    """A Supported tag proposed for the Title, with its Score."""

    tag: str = Field(description="A Supported tag.", examples=["python"])
    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Estimated probability that the Tag applies to the Title, in [0, 1].",
        examples=[0.97],
    )


class SuggestResponse(BaseModel):
    """The Top tags of one Title, split at the Score cut-off applied, and who answered."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "tagger": "linear",
                    "version": "v1.3.0",
                    "score_cutoff": 0.3,
                    "suggestions": [
                        {"tag": "python", "score": 0.97},
                        {"tag": "json", "score": 0.91},
                    ],
                    "below_cutoff": [
                        {"tag": "python-3.x", "score": 0.12},
                        {"tag": "dictionary", "score": 0.05},
                        {"tag": "parsing", "score": 0.03},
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
        max_length=N_TOP_TAGS,
        description=(
            "Top tags whose Score reaches the Score cut-off, ranked by descending Score, ties "
            "broken by Tag name. May be empty."
        ),
    )
    below_cutoff: list[SuggestionModel] = Field(
        max_length=N_TOP_TAGS,
        description=(
            "The other Top tags, whose Score is below the Score cut-off, ranked the same way. "
            f"With the Suggestions, they make the {N_TOP_TAGS} Top tags, or every Supported tag "
            f"when the Tagger supports fewer."
        ),
    )


SUGGEST_REQUEST_EXAMPLES: Final[dict[str, Any]] = {
    "linear": {
        "summary": "Linear tagger, at its Tuned cut-off",
        "value": {"title": "How do I parse JSON in Python?", "tagger": "linear"},
    },
    "transformer": {
        "summary": "Transformer tagger, at its Tuned cut-off",
        "value": {"title": "How do I parse JSON in Python?", "tagger": "transformer"},
    },
    "chosen_cutoff": {
        "summary": "Linear tagger, at a chosen Score cut-off",
        "value": {
            "title": "How do I parse JSON in Python?",
            "tagger": "linear",
            "score_cutoff": 0.3,
        },
    },
}
"""The request examples shown by `/docs`: one per Tagger, and one with a Score cut-off."""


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


class TaggerCatalogueEntry(BaseModel):
    """One Tagger kind in the catalogue: what it is and, when loaded, what it serves."""

    kind: TaggerKind = Field(description="The Tagger kind, as `POST /suggest` takes it.")
    name: str = Field(description="Display name of the Tagger.", examples=["Linear tagger"])
    description: str = Field(
        description="What the Tagger is, and which model of the assignment it stands for."
    )
    loaded: bool = Field(description="Whether this Tagger answers `POST /suggest`.")
    version: str | None = Field(
        description=(
            f"Version of the loaded Tagger: its Release tag, or '{DEV_VERSION}' outside a "
            "Release; null when not loaded."
        )
    )
    tuned_cutoff: float | None = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Tuned cut-off of the loaded Tagger, the Score cut-off `POST /suggest` applies "
            "when the request chooses none; null when not loaded."
        ),
    )
    n_supported_tags: int | None = Field(
        ge=0,
        description="Number of Supported tags the loaded Tagger can suggest; null when not loaded.",
    )


class TaggerCatalogue(BaseModel):
    """Every known Tagger kind, loaded or not, in a fixed order.

    The example shows both Taggers loaded: OpenAPI drops null values from examples, so an
    unloaded entry would lose its null ``version``, ``tuned_cutoff`` and ``n_supported_tags``.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "taggers": [
                        {
                            "kind": "linear",
                            "name": TAGGER_ABOUT["linear"].name,
                            "description": TAGGER_ABOUT["linear"].description,
                            "loaded": True,
                            "version": "v1.3.0",
                            "tuned_cutoff": 0.3,
                            "n_supported_tags": 86,
                        },
                        {
                            "kind": "transformer",
                            "name": TAGGER_ABOUT["transformer"].name,
                            "description": TAGGER_ABOUT["transformer"].description,
                            "loaded": True,
                            "version": "v1.3.0",
                            "tuned_cutoff": 0.25,
                            "n_supported_tags": 86,
                        },
                    ]
                }
            ]
        }
    )

    taggers: list[TaggerCatalogueEntry] = Field(
        description="One entry per known Tagger kind, whether or not it is loaded."
    )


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
        request: Annotated[SuggestRequest, Body(openapi_examples=SUGGEST_REQUEST_EXAMPLES)],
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
        top = tagger.top_tags(request.title, request.score_cutoff)
        _log_request(
            request,
            start,
            version=tagger.metadata.version,
            score_cutoff=top.score_cutoff,
            n_suggestions=len(top.suggestions),
        )
        return suggest_response(tagger, top)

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

    @app.get(
        "/taggers",
        response_model=TaggerCatalogue,
        summary="Describe every known Tagger",
    )
    def catalogue() -> TaggerCatalogue:
        """The Tagger catalogue: every known Tagger kind, loaded or not; always 200.

        A Tagger that is not loaded has a null `version`, `tuned_cutoff` and `n_supported_tags`.
        """
        return TaggerCatalogue(
            taggers=[_catalogue_entry(kind, taggers.get(kind)) for kind in get_args(TaggerKind)]
        )

    return app


def _catalogue_entry(kind: TaggerKind, tagger: Tagger | None) -> TaggerCatalogueEntry:
    about = TAGGER_ABOUT[kind]
    if tagger is None:
        return TaggerCatalogueEntry(
            kind=kind,
            name=about.name,
            description=about.description,
            loaded=False,
            version=None,
            tuned_cutoff=None,
            n_supported_tags=None,
        )
    return TaggerCatalogueEntry(
        kind=kind,
        name=about.name,
        description=about.description,
        loaded=True,
        version=tagger.metadata.version,
        tuned_cutoff=tagger.score_cutoff,
        n_supported_tags=len(tagger.supported_tags),
    )


def suggest_response(tagger: Tagger, top: TopTags) -> SuggestResponse:
    """The `POST /suggest` response for Top tags from ``tagger``; `so-tagger suggest --json`
    prints the same, so a script can switch between the command and the API."""
    # Validated from a dict: ``Tagger.kind`` is a ``str``, checked here against ``TaggerKind``.
    return SuggestResponse.model_validate(
        {
            "tagger": tagger.kind,
            "version": tagger.metadata.version,
            "score_cutoff": top.score_cutoff,
            "suggestions": _response_tags(top.suggestions),
            "below_cutoff": _response_tags(top.below_cutoff),
        }
    )


def _response_tags(suggestions: tuple[Suggestion, ...]) -> list[SuggestionModel]:
    return [SuggestionModel(tag=s.tag, score=s.score) for s in suggestions]


def _tagger_status(tagger: Tagger | None) -> TaggerStatus:
    if tagger is None:
        return TaggerStatus(loaded=False, version=None, n_supported_tags=0)
    return TaggerStatus(
        loaded=True, version=tagger.metadata.version, n_supported_tags=len(tagger.supported_tags)
    )


def _log_request(
    request: SuggestRequest,
    start: float,
    *,
    version: str | None = None,
    score_cutoff: float | None = None,
    n_suggestions: int | None = None,
) -> None:
    """One structured line per request, with the latency of the Tagger that answered.

    It records the Score cut-off applied, whether it is the Tuned cut-off or the caller's
    choice, and the number of Suggestions. The Title itself is only logged at debug level.
    """
    origin: ScoreCutoffOrigin = "tuned" if request.score_cutoff is None else "chosen"
    fields = {
        "event": "suggest",
        "tagger": request.tagger,
        "version": version,
        "title_length": len(request.title),
        "score_cutoff": score_cutoff,
        "score_cutoff_origin": origin,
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
