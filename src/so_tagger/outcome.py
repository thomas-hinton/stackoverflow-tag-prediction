"""The outcome of a pipeline run: passed, rejected or error, and why.

A run leaves evidence behind: the quality-gate verdict of each Tagger kind, the comparison file
and, for a real run, the conclusion of the pull request's ``ci`` check. ``classify`` turns it into
an outcome:

- **rejected** when at least one piece of evidence speaks against the Candidate or its pull
  request: a failed gate, a regression or a failed CI. Every cause is reported, and evidence
  missing elsewhere does not hide it;
- **error** when nothing does but some evidence is missing or unreadable: an infrastructure
  failure, which says nothing about the Candidate;
- **passed** when every piece of evidence is there and good.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from so_tagger.comparison import ComparisonError, TaggerComparison
from so_tagger.release import COMPARISON_SCHEMA_VERSION


class OutcomeName(StrEnum):
    PASSED = "passed"
    REJECTED = "rejected"
    ERROR = "error"

    @property
    def exit_code(self) -> int:
        """Neither 1 nor 2: a crash of the command itself exits with 1, a bad call with 2."""
        return {OutcomeName.PASSED: 0, OutcomeName.REJECTED: 3, OutcomeName.ERROR: 4}[self]


class CiConclusion(StrEnum):
    """How the ``ci`` check of the pull request ended; ``missing`` when it never appeared."""

    SUCCESS = "success"
    FAILURE = "failure"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed-out"
    MISSING = "missing"


@dataclass(frozen=True, slots=True)
class Outcome:
    """The verdict on a run and its causes, the ones that decided it first."""

    name: OutcomeName
    causes: tuple[str, ...]

    def text(self) -> str:
        """The outcome alone on the first line, then one line per cause."""
        return "\n".join([self.name.value, *self.causes]) + "\n"

    def markdown(self) -> str:
        """The outcome and its causes, for a run summary or a pull request comment."""
        return "\n".join(
            [f"**Outcome: {self.name.value}**", "", *(f"- {cause}" for cause in self.causes), ""]
        )


def classify(
    gates: Mapping[str, str], comparison_path: Path, ci: CiConclusion | None = None
) -> Outcome:
    """The outcome of a run from its evidence.

    ``gates`` maps each Tagger kind to its quality-gate verdict: ``passed``, ``failed``, or
    anything else when it is absent or unreadable. ``comparison_path`` may not exist. Without
    ``ci``, CI is not part of the verdict, as in a dry run.
    """
    rejections: list[str] = []
    errors: list[str] = []

    failed = [kind for kind, verdict in gates.items() if verdict == "failed"]
    unread = {kind: v for kind, v in gates.items() if v not in ("passed", "failed")}
    rejections += [f"Quality gate: the {kind} Tagger failed." for kind in failed]
    errors += [
        f"Quality gate: the verdict of the {kind} Tagger is missing or unreadable "
        f"({verdict or 'empty'})."
        for kind, verdict in unread.items()
    ]
    if failed:
        gates_state = f"the quality gate failed ({', '.join(failed)})"
    elif unread:
        gates_state = f"the quality gate has no verdict ({', '.join(unread)})"
    else:
        gates_state = "the quality gates passed"

    comparison_state = "the comparison has no verdict"
    if comparison_path.exists():
        try:
            regressions = _read_regressions(comparison_path, tuple(gates))
        except ComparisonError as error:
            errors.append(f"Comparison: {error}")
        else:
            rejections += [f"Comparison: {regression.reason()}" for regression in regressions]
            comparison_state = f"the comparison {'failed' if regressions else 'passed'}"
    elif not unread:  # without both gate verdicts, the comparison is not expected to run
        errors.append(
            f"Comparison: there is no comparison file at {comparison_path}: "
            "the comparison crashed or never ran."
        )

    if ci is CiConclusion.FAILURE:
        rejections.append(
            f"CI: the ci check of the pull request failed; {gates_state} and {comparison_state}."
        )
    elif ci not in (None, CiConclusion.SUCCESS):
        errors.append(f"CI: the ci check of the pull request gave no verdict ({ci}).")

    if rejections:
        return Outcome(OutcomeName.REJECTED, (*rejections, *errors))
    if errors:
        return Outcome(OutcomeName.ERROR, tuple(errors))
    ci_state = "CI is not part of this verdict" if ci is None else "the ci check succeeded"
    return Outcome(
        OutcomeName.PASSED,
        (f"Both quality gates and the comparison passed; {ci_state}.",),
    )


def _read_regressions(path: Path, kinds: tuple[str, ...]) -> list[TaggerComparison]:
    """The Tagger kinds that fail in a comparison file; empty when the comparison passed.

    Raises ``ComparisonError`` when the file gives no verdict on every kind.
    """
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:  # ValueError: bad JSON or bad UTF-8
        raise ComparisonError(f"{path} is not a comparison file: {error}.") from error
    if not isinstance(report, dict):
        raise ComparisonError(f"{path} is not a comparison file: it is not a JSON object.")
    if report.get("schema_version") != COMPARISON_SCHEMA_VERSION:
        raise ComparisonError(
            f"{path} has schema_version {report.get('schema_version')!r}, "
            f"not {COMPARISON_SCHEMA_VERSION}."
        )
    taggers = report.get("taggers")
    if not isinstance(taggers, dict) or set(taggers) != set(kinds):
        raise ComparisonError(f"{path} does not compare exactly the {' and '.join(kinds)} Taggers.")
    regressions = [
        _tagger_comparison(path, kind, taggers[kind])
        for kind in kinds
        if not _verdict(path, taggers[kind])
    ]
    if _verdict(path, report) == bool(regressions):
        raise ComparisonError(f"{path} contradicts itself: its verdict is not its Taggers'.")
    return regressions


def _verdict(path: Path, entry: Any) -> bool:
    passed = entry.get("passed") if isinstance(entry, dict) else None
    if not isinstance(passed, bool):
        raise ComparisonError(f"{path} is incomplete: a 'passed' verdict is missing.")
    return passed


def _tagger_comparison(path: Path, kind: str, entry: Mapping[str, Any]) -> TaggerComparison:
    try:
        return TaggerComparison(
            tagger=kind,
            candidate_micro_f1=float(entry["candidate_micro_f1"]),
            production_micro_f1=float(entry["production_micro_f1"]),
            tolerance=float(entry["tolerance"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ComparisonError(
            f"{path} is incomplete: the {kind} Tagger's scores are missing."
        ) from error
