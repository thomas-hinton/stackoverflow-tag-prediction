"""The comparison of a Candidate with the Production release, run before a Release is published.

Both Taggers of each kind are evaluated on the Candidate's test split, with micro-F1 computed by
``evaluate_tagger`` over the Candidate's Supported tags: a Supported tag the Production release
does not know scores nothing for it, and a Tag only the Production release supports is outside
the measure. A Tagger kind passes when the Candidate's micro-F1 is at least the Production
release's minus the configured tolerance; the comparison passes only when every kind passes. It
does not replace the quality gate, which checks each Tagger against an absolute floor.

The comparison file written by ``compare`` is built by ``Comparison.to_json``; its schema is
documented in ``docs/metrics.md``.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from so_tagger import __version__
from so_tagger.domain import Question
from so_tagger.evaluation import evaluate_tagger
from so_tagger.release import markdown_row
from so_tagger.taggers import Tagger

COMPARISON_SCHEMA_VERSION = 1

FLOAT_MARGIN = 1e-9

CANDIDATE = "Candidate"
PRODUCTION_RELEASE = "Production release"


class ComparisonError(ValueError):
    """The Candidate and the Production release cannot be compared."""


@dataclass(frozen=True, slots=True)
class Side:
    """What one side of the comparison holds: its version, Supported tags and data size."""

    version: str
    supported_tags: tuple[str, ...]
    n_questions: int
    """Questions its Taggers were trained and tuned on (train plus validation)."""

    def to_json(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "n_supported_tags": len(self.supported_tags),
            "n_questions": self.n_questions,
        }


@dataclass(frozen=True, slots=True)
class TaggerComparison:
    """One Tagger kind of the Candidate next to the same kind in the Production release."""

    tagger: str
    candidate_micro_f1: float
    production_micro_f1: float
    tolerance: float

    @property
    def difference(self) -> float:
        """How far the Candidate scores above the Production release (negative when below)."""
        return self.candidate_micro_f1 - self.production_micro_f1

    @property
    def passed(self) -> bool:
        # The margin keeps a difference of exactly -tolerance from failing on float rounding.
        return self.difference >= -self.tolerance - FLOAT_MARGIN

    def reason(self) -> str:
        """Why the Tagger kind fails the comparison, in one line."""
        return (
            f"The {self.tagger} Tagger regresses: the {CANDIDATE}'s test micro-F1 "
            f"{self.candidate_micro_f1:.4f} is below the {PRODUCTION_RELEASE}'s "
            f"{self.production_micro_f1:.4f} minus the tolerance {self.tolerance:.4f} "
            f"(difference {self.difference:+.4f})."
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "candidate_micro_f1": self.candidate_micro_f1,
            "production_micro_f1": self.production_micro_f1,
            "difference": self.difference,
            "tolerance": self.tolerance,
            "passed": self.passed,
        }


@dataclass(frozen=True, slots=True)
class Comparison:
    """The verdict on a Candidate: every Tagger kind against the Production release."""

    candidate: Side
    production: Side
    taggers: tuple[TaggerComparison, ...]
    n_test_questions: int
    tolerance: float

    @property
    def passed(self) -> bool:
        """True when every Tagger kind passes: a Release always holds all of them."""
        return all(tagger.passed for tagger in self.taggers)

    @property
    def failures(self) -> tuple[TaggerComparison, ...]:
        return tuple(tagger for tagger in self.taggers if not tagger.passed)

    @property
    def added_tags(self) -> list[str]:
        """Supported tags of the Candidate that the Production release does not know."""
        return sorted(set(self.candidate.supported_tags) - set(self.production.supported_tags))

    @property
    def removed_tags(self) -> list[str]:
        """Supported tags of the Production release that the Candidate no longer supports."""
        return sorted(set(self.production.supported_tags) - set(self.candidate.supported_tags))

    def to_json(self, git_commit: str | None) -> dict[str, Any]:
        """The JSON object written to the comparison file (schema in ``docs/metrics.md``)."""
        return {
            "schema_version": COMPARISON_SCHEMA_VERSION,
            "passed": self.passed,
            "tolerance": self.tolerance,
            "split": "test",
            "n_test_questions": self.n_test_questions,
            "candidate": self.candidate.to_json(),
            "production": self.production.to_json(),
            "supported_tags": {"added": self.added_tags, "removed": self.removed_tags},
            "taggers": {tagger.tagger: tagger.to_json() for tagger in self.taggers},
            "git_commit": git_commit,
            "package_version": __version__,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }

    def markdown(self) -> str:
        """A Markdown table of the verdicts, for a run summary, a pull request or Release notes."""
        verdict = "passed" if self.passed else "failed"
        candidate = f"{CANDIDATE} ({self.candidate.version})"
        production = f"{PRODUCTION_RELEASE} ({self.production.version})"
        rows = [
            markdown_row(
                f"{tagger.tagger.capitalize()} tagger",
                [
                    f"{tagger.candidate_micro_f1:.4f}",
                    f"{tagger.production_micro_f1:.4f}",
                    f"{tagger.difference:+.4f}",
                    "passed" if tagger.passed else "**failed**",
                ],
            )
            for tagger in self.taggers
        ]
        return "\n".join(
            [
                f"## {candidate} against the {production}: {verdict}",
                "",
                f"Test micro-F1 on the {CANDIDATE}'s {self.n_test_questions} test Questions, "
                f"over its {len(self.candidate.supported_tags)} Supported tags. A Tagger passes "
                f"when it scores at least the {PRODUCTION_RELEASE}'s micro-F1 minus the "
                f"tolerance, {self.tolerance:.4f}.",
                "",
                markdown_row("Tagger", [candidate, production, "Difference", "Verdict"]),
                markdown_row("---", ["---:", "---:", "---:", "---"]),
                *rows,
                "",
                markdown_row("", [CANDIDATE, PRODUCTION_RELEASE]),
                markdown_row("---", ["---:", "---:"]),
                markdown_row(
                    "Questions trained and tuned on",
                    [str(self.candidate.n_questions), str(self.production.n_questions)],
                ),
                markdown_row(
                    "Supported tags",
                    [
                        str(len(self.candidate.supported_tags)),
                        str(len(self.production.supported_tags)),
                    ],
                ),
                "",
                f"- **Supported tags added**: {_tag_list(self.added_tags)}",
                f"- **Supported tags removed**: {_tag_list(self.removed_tags)}",
                "",
            ]
        )


def compare_with_production(
    candidate: Mapping[str, Tagger],
    production: Mapping[str, Tagger],
    candidate_supported_tags: Sequence[str],
    test: Sequence[Question],
    tolerance: float,
) -> Comparison:
    """Evaluate each Tagger kind of both sides on the Candidate's test Questions.

    ``candidate`` and ``production`` map each Tagger kind to its Tagger and must hold the same
    kinds. ``candidate_supported_tags`` are those of the prepared data the Candidate was trained
    on: every Candidate Tagger must support exactly them. Raises ``ComparisonError`` otherwise,
    or when the Taggers of one side do not share a version and Supported tags.
    """
    if not candidate or set(candidate) != set(production):
        raise ComparisonError(
            f"The {CANDIDATE} ({', '.join(sorted(candidate)) or 'no Tagger'}) and the "
            f"{PRODUCTION_RELEASE} ({', '.join(sorted(production)) or 'no Tagger'}) must hold "
            "the same Tagger kinds."
        )
    for kind, tagger in candidate.items():
        if tagger.supported_tags != tuple(candidate_supported_tags):
            raise ComparisonError(
                f"The {CANDIDATE}'s {kind} Tagger was not trained on the prepared data: its "
                "Supported tags differ from those of the prepared data."
            )
    measured = tuple(candidate_supported_tags)
    return Comparison(
        candidate=_side(CANDIDATE, candidate),
        production=_side(PRODUCTION_RELEASE, production),
        taggers=tuple(
            TaggerComparison(
                tagger=kind,
                candidate_micro_f1=evaluate_tagger(candidate[kind], test, measured).micro_f1,
                production_micro_f1=evaluate_tagger(production[kind], test, measured).micro_f1,
                tolerance=tolerance,
            )
            for kind in candidate
        ),
        n_test_questions=len(test),
        tolerance=tolerance,
    )


def _side(name: str, taggers: Mapping[str, Tagger]) -> Side:
    """The version, Supported tags and data size shared by the Taggers of one side."""
    metadata = [tagger.metadata for tagger in taggers.values()]
    for field, values in (
        ("version", {m.version for m in metadata}),
        ("Supported tags", {m.supported_tags for m in metadata}),
    ):
        if len(values) > 1:
            raise ComparisonError(
                f"The Taggers of the {name} do not share the same {field}: they do not come "
                "from the same Release or training run."
            )
    first = metadata[0]
    return Side(
        version=first.version,
        supported_tags=first.supported_tags,
        n_questions=sum(first.split_sizes.values()),
    )


def _tag_list(tags: Sequence[str]) -> str:
    return ", ".join(f"`{tag}`" for tag in tags) or "none"
