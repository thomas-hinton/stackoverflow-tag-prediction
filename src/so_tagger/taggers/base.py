"""The Tagger contract shared by every Tagger kind.

A Tagger is trained from the training Questions (and the validation Questions, used for
tuning) plus the project configuration. It exposes its Supported tags, fixed at training time,
and its Tuned cut-off, tuned on the validation split by ``so_tagger.taggers.train_tagger``; it
scores batches of Titles and turns one Title into Top tags split at a Score cut-off (the
caller's, or the Tuned cut-off) through the shared Suggestion policy. It is saved to a directory
holding its model files and a ``metadata.json`` file, and loaded back with
``so_tagger.taggers.load_tagger``.

A new Tagger kind subclasses ``Tagger`` and implements ``train``, ``score``, ``_save_model`` and
``_load_model``; everything else comes from this class.
"""

import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar, Self

import numpy as np
import numpy.typing as npt

from so_tagger import __version__
from so_tagger.config import ProjectConfig
from so_tagger.domain import Question, SuggestionList, TopTags
from so_tagger.suggestion_policy import rank_top_tags

METADATA_FILE = "metadata.json"
DEV_VERSION = "dev"
"""The version of a Tagger that does not come from a Release."""

ScoreMatrix = npt.NDArray[np.float64]
"""Per-Tag Scores in [0, 1]: one row per Title, one column per Supported tag, in order."""


class TaggerError(ValueError):
    """A Tagger directory is missing, incomplete or of an unexpected kind."""


@dataclass(frozen=True, slots=True)
class TaggerMetadata:
    """What a saved Tagger directory records about the Tagger it holds."""

    kind: str
    supported_tags: tuple[str, ...]
    score_cutoff: float | None
    """None until ``train_tagger`` tunes it on the validation split."""
    validation_micro_f1: float | None
    """The micro-F1 the tuned Score cut-off reaches on the validation split."""
    frequency_cutoff: int
    training_config: dict[str, Any]
    """The hyperparameters: the Tagger's section of the configuration."""
    seed: int
    split_sizes: dict[str, int]
    """Number of train and validation Questions the Tagger was trained and tuned on."""
    training_seconds: float | None
    """Wall-clock time of training plus Score cut-off tuning."""
    package_version: str
    created_at: str
    training_details: dict[str, Any] = field(default_factory=dict)
    """What a Tagger kind learns about its own training beyond the hyperparameters, such as
    the Transformer tagger's maximum sequence length and kept epoch. Empty for the Linear
    tagger, and absent from metadata written before it existed."""
    version: str = DEV_VERSION
    """The Release tag the Tagger was packaged for (``so-tagger package``), or ``dev`` for a
    Tagger fresh from ``train``. Absent from metadata written before it existed."""

    @classmethod
    def at_training(
        cls,
        kind: str,
        train: Sequence[Question],
        validation: Sequence[Question],
        config: ProjectConfig,
        training_config: dict[str, Any],
    ) -> Self:
        """Metadata of a Tagger trained now: its Supported tags are the training Tags.

        The Score cut-off is left untuned.
        """
        return cls(
            kind=kind,
            supported_tags=tuple(sorted({tag for question in train for tag in question.tags})),
            score_cutoff=None,
            validation_micro_f1=None,
            frequency_cutoff=config.data.frequency_cutoff,
            training_config=training_config,
            seed=config.seed,
            split_sizes={"train": len(train), "validation": len(validation)},
            training_seconds=None,
            package_version=__version__,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )

    def to_json(self) -> str:
        """The content of ``metadata.json``."""
        return json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n"

    def write(self, directory: Path) -> None:
        (directory / METADATA_FILE).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def read(cls, directory: Path) -> Self:
        path = directory / METADATA_FILE
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise TaggerError(
                f"No Tagger in {directory}: {METADATA_FILE} is missing; run `train` first."
            ) from error
        try:
            metadata = cls(**{**raw, "supported_tags": tuple(raw["supported_tags"])})
        except (KeyError, TypeError) as error:
            raise TaggerError(
                f"{path} is not valid Tagger metadata ({error}); run `train` again."
            ) from error
        if metadata.score_cutoff is None:
            raise TaggerError(f"{path} has no tuned Score cut-off; run `train` again.")
        return metadata


class Tagger(ABC):
    """A trained model that turns a Title into Top tags and a Suggestion list."""

    kind: ClassVar[str]

    def __init__(self, metadata: TaggerMetadata) -> None:
        self._metadata = metadata

    @classmethod
    @abstractmethod
    def train(
        cls,
        train: Sequence[Question],
        validation: Sequence[Question],
        config: ProjectConfig,
    ) -> Self:
        """Train a Tagger whose Supported tags are the Tags of the training Questions."""

    @abstractmethod
    def score(self, titles: Sequence[str]) -> ScoreMatrix:
        """Per-Tag Scores for a batch of Titles, columns ordered as ``supported_tags``."""

    @abstractmethod
    def _save_model(self, directory: Path) -> None:
        """Write the model files (everything but the metadata) to ``directory``."""

    @classmethod
    @abstractmethod
    def _load_model(cls, directory: Path, metadata: TaggerMetadata) -> Self:
        """Rebuild the Tagger from the files written by ``_save_model``."""

    @property
    def metadata(self) -> TaggerMetadata:
        return self._metadata

    @property
    def supported_tags(self) -> tuple[str, ...]:
        return self._metadata.supported_tags

    @property
    def score_cutoff(self) -> float:
        """The Tuned cut-off; raises ``TaggerError`` before tuning."""
        if self._metadata.score_cutoff is None:
            raise TaggerError(
                f"The {self.kind} Tagger has no Score cut-off yet: train it with `train_tagger`."
            )
        return self._metadata.score_cutoff

    def record_tuning(
        self, score_cutoff: float, validation_micro_f1: float, training_seconds: float
    ) -> None:
        """Store the Score cut-off tuned on the validation split, and the training time."""
        self._metadata = replace(
            self._metadata,
            score_cutoff=score_cutoff,
            validation_micro_f1=validation_micro_f1,
            training_seconds=round(training_seconds, 3),
        )

    def top_tags(self, title: str, score_cutoff: float | None = None) -> TopTags:
        """The Top tags of one Title, split at ``score_cutoff`` by the Suggestion policy.

        Without a ``score_cutoff``, the Tuned cut-off applies.
        """
        scores = self.score([title])[0]
        return rank_top_tags(
            dict(zip(self.supported_tags, scores.tolist(), strict=True)),
            self.score_cutoff if score_cutoff is None else score_cutoff,
        )

    def suggest(self, title: str, score_cutoff: float | None = None) -> SuggestionList:
        """The Suggestion list for one Title: its Top tags that reach the Score cut-off.

        Without a ``score_cutoff``, the Tuned cut-off applies. The list may be empty.
        """
        return self.top_tags(title, score_cutoff).suggestions

    def save(self, directory: Path) -> None:
        """Save the model files and ``metadata.json`` to ``directory``."""
        directory.mkdir(parents=True, exist_ok=True)
        self._save_model(directory)
        self._metadata.write(directory)

    @classmethod
    def load(cls, directory: Path) -> Self:
        """Load a Tagger of this kind saved with ``save``."""
        metadata = TaggerMetadata.read(directory)
        if metadata.kind != cls.kind:
            raise TaggerError(
                f"{directory} holds a '{metadata.kind}' Tagger, not a '{cls.kind}' one."
            )
        return cls._load_model(directory, metadata)
