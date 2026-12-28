"""The frozen train/validation/test split of the prepared Questions.

A Question and all its Tags go to exactly one set. The split uses multi-label iterative
stratification (Sechidis, Tsoumakas and Vlahavas, 2011): the rarest Tags are placed first, each
of their Questions going to the set that still lacks the most of that Tag. This keeps even the
rarest Supported tags present in the test split, as ADR 0003 requires. Set sizes are fixed up
front from the ratios, and every random choice comes from one seeded generator, so the same
input and seed always give the same split.

A Release's split is append-only (ADR 0008): ``extend_split`` keeps every Question of the
Previous split in its set and assigns only the new Questions, so that no test Question was seen
in training by the Production release.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from so_tagger.config import SplitConfig
from so_tagger.dataset import read_questions, write_questions
from so_tagger.domain import Question

SPLIT_NAMES = ("train", "validation", "test")


class SplitError(ValueError):
    """The split cannot be produced or breaks the validation rule."""


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    train: tuple[Question, ...]
    validation: tuple[Question, ...]
    test: tuple[Question, ...]

    def sets(self) -> dict[str, tuple[Question, ...]]:
        return {"train": self.train, "validation": self.validation, "test": self.test}

    def summary(self) -> str:
        sizes = ", ".join(f"{len(questions)} {name}" for name, questions in self.sets().items())
        return f"Split into {sizes} Questions."


def split_questions(
    questions: Sequence[Question],
    supported_tags: Sequence[str],
    split_config: SplitConfig,
    seed: int,
) -> DatasetSplit:
    """Split Questions into train, validation and test sets.

    Raises ``SplitError`` naming the offending Tags if a Supported tag is absent from the
    training split.
    """
    rng = np.random.default_rng(seed)
    tag_counts = _tag_counts(questions)
    wanted = [
        {tag: ratio * count for tag, count in tag_counts.items()} for ratio in split_config.ratios()
    ]
    assigned = _stratify(questions, wanted, split_config.ratios(), rng)
    train, validation, test = (_by_id(questions) for questions in assigned)
    _check_training_covers(train, supported_tags)
    return DatasetSplit(train=train, validation=validation, test=test)


@dataclass(frozen=True, slots=True)
class ExtendedSplit:
    """A Split that extends a Previous split, and how it differs from it."""

    split: DatasetSplit
    kept: int
    new: int
    removed: int
    moved: int

    def summary(self) -> str:
        return (
            f"{self.split.summary()}\nPrevious split extended: {self.kept} kept, {self.new} new, "
            f"{self.removed} removed, {self.moved} moved to train by the training coverage rule."
        )


def extend_split(
    questions: Sequence[Question],
    supported_tags: Sequence[str],
    previous: DatasetSplit,
    split_config: SplitConfig,
    seed: int,
) -> ExtendedSplit:
    """Extend the Previous split with the prepared Questions it does not hold.

    Every Question of ``previous`` still in ``questions`` keeps its set, and the others leave
    it. Only the new Questions are assigned, iteratively stratified as in ``split_questions``.
    """
    previous_set = {
        question.id: index
        for index, questions_of_set in enumerate(previous.sets().values())
        for question in questions_of_set
    }
    current_ids = {question.id for question in questions}
    assigned: list[list[Question]] = [[] for _ in SPLIT_NAMES]
    new = []
    for question in questions:
        if question.id in previous_set:
            assigned[previous_set[question.id]].append(question)
        else:
            new.append(question)

    # Each set wants its ratio of every Tag over the whole prepared dataset, minus what it
    # already holds, so that new Questions compensate the imbalance of old ones.
    rng = np.random.default_rng(seed)
    tag_counts = _tag_counts(questions)
    wanted = [
        {tag: ratio * count - held[tag] for tag, count in tag_counts.items()}
        for ratio, held in zip(split_config.ratios(), map(_tag_counts, assigned), strict=True)
    ]
    for index, placed in enumerate(_stratify(new, wanted, split_config.ratios(), rng)):
        assigned[index].extend(placed)

    moved = _cover_training(assigned[0], assigned[1], assigned[2], supported_tags)
    train, validation, test = (_by_id(questions) for questions in assigned)
    _check_training_covers(train, supported_tags)
    return ExtendedSplit(
        split=DatasetSplit(train=train, validation=validation, test=test),
        kept=len(questions) - len(new),
        new=len(new),
        removed=len(set(previous_set) - current_ids),
        moved=moved,
    )


def _cover_training(
    train: list[Question],
    validation: list[Question],
    test: list[Question],
    supported_tags: Sequence[str],
) -> int:
    """The training coverage rule: for each Supported tag absent from train, move the
    validation Question with that Tag and the smallest id to train. Returns how many moved.

    The test set is never touched: raises ``SplitError`` if a Supported tag is only there.
    """
    moved = 0
    for tag in sorted(supported_tags):
        if any(tag in question.tags for question in train):
            continue
        candidates = [question for question in validation if tag in question.tags]
        if candidates:
            question = min(candidates, key=lambda candidate: candidate.id)
            validation.remove(question)
            train.append(question)
            moved += 1
    present = {tag for question in [*train, *validation] for tag in question.tags}
    only_in_test = sorted(
        {tag for question in test for tag in question.tags} & set(supported_tags) - present
    )
    if only_in_test:
        raise SplitError(
            f"Supported tags only in the test split: {', '.join(only_in_test)}. The test split "
            "of the Previous split is never changed, so these Tags cannot be learned; see "
            'docs/operations.md, "Regenerating the split", for what to do.'
        )
    return moved


def read_split(directory: Path) -> DatasetSplit:
    """Read back a Split written by ``write_split``."""
    train, validation, test = (
        tuple(read_questions(directory / f"{name}.jsonl")) for name in SPLIT_NAMES
    )
    return DatasetSplit(train=train, validation=validation, test=test)


def write_split(split: DatasetSplit, directory: Path) -> None:
    """Write one JSON Lines file per set, Questions sorted by id."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, questions in split.sets().items():
        write_questions(questions, directory / f"{name}.jsonl")


def _by_id(questions: Sequence[Question]) -> tuple[Question, ...]:
    return tuple(sorted(questions, key=lambda question: question.id))


def _tag_counts(questions: Sequence[Question]) -> Counter[str]:
    return Counter(tag for question in questions for tag in set(question.tags))


def _stratify(
    questions: Sequence[Question],
    wanted: list[dict[str, float]],
    ratios: tuple[float, ...],
    rng: np.random.Generator,
) -> list[list[Question]]:
    """Assign ``questions`` to the sets, rarest Tags first, each Question to the open set that
    wants its Tag most; set sizes follow ``ratios`` applied to ``questions``. Updates ``wanted``.
    """
    by_id = _by_id(questions)
    unassigned = [by_id[index] for index in rng.permutation(len(by_id))]
    capacity = _set_sizes(len(unassigned), ratios)
    assigned: list[list[Question]] = [[] for _ in ratios]
    while unassigned:
        remaining = _tag_counts(unassigned)
        rarest = min(remaining, key=lambda tag: (remaining[tag], tag))
        for question in (q for q in unassigned if rarest in q.tags):
            target = _choose_set(rarest, wanted, capacity, rng)
            assigned[target].append(question)
            capacity[target] -= 1
            for tag in question.tags:
                wanted[target][tag] -= 1
        unassigned = [question for question in unassigned if rarest not in question.tags]
    return assigned


def _set_sizes(total: int, ratios: tuple[float, ...]) -> list[int]:
    """Round ``total * ratio`` per set with the largest remainder method, so sizes sum up."""
    exact = [total * ratio for ratio in ratios]
    sizes = [int(value) for value in exact]
    by_remainder = sorted(range(len(ratios)), key=lambda i: (sizes[i] - exact[i], i))
    for index in by_remainder[: total - sum(sizes)]:
        sizes[index] += 1
    return sizes


def _choose_set(
    tag: str, wanted: list[dict[str, float]], capacity: list[int], rng: np.random.Generator
) -> int:
    """The open set that wants the Tag most, then the one with most room, then at random."""
    open_sets = [index for index, room in enumerate(capacity) if room > 0]
    best = max((wanted[index][tag], capacity[index]) for index in open_sets)
    tied = [index for index in open_sets if (wanted[index][tag], capacity[index]) == best]
    return tied[int(rng.integers(len(tied)))] if len(tied) > 1 else tied[0]


def _check_training_covers(train: Sequence[Question], supported_tags: Sequence[str]) -> None:
    present = {tag for question in train for tag in question.tags}
    missing = sorted(set(supported_tags) - present)
    if missing:
        raise SplitError(
            f"Supported tags absent from the training split: {', '.join(missing)}. "
            "Every Supported tag must appear at least once in training; check the "
            "frequency cut-off and the split ratios."
        )
