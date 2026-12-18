"""Domain types shared by data preparation, the Taggers and the interfaces.

Names follow GLOSSARY.md: a Question has a Title and Tags, a Tagger turns a Title into Top
tags split at a Score cut-off, and each Suggestion is a Top tag with its Score that reaches it.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Question:
    """A StackOverflow Question: its post id, its Title and its ordered Tags."""

    id: int
    title: str
    tags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Suggestion:
    """A Supported tag proposed for a Title, with its Score in [0, 1]."""

    tag: str
    score: float


SuggestionList = tuple[Suggestion, ...]
"""Suggestions for one Title, ranked by descending Score, ties broken by Tag name; at most five
entries, and possibly none."""


@dataclass(frozen=True, slots=True)
class TopTags:
    """The Top tags of one Title, split at the Score cut-off that was applied.

    ``suggestions`` holds the Top tags whose Score reaches ``score_cutoff`` and
    ``below_cutoff`` the others. Both are ranked by descending Score, ties broken by Tag name;
    together they hold five Tags, or every Supported tag when there are fewer.
    """

    score_cutoff: float
    suggestions: SuggestionList
    below_cutoff: tuple[Suggestion, ...]
