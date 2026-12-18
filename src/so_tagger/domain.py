"""Domain types shared by data preparation, the Taggers and the interfaces.

Names follow GLOSSARY.md: a Question has a Title and Tags, a Tagger turns a Title into its Top
tags, split at a Score cut-off into the Suggestion list and the Top tags below the cut-off, and
each Suggestion is a Supported tag with its Score.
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
    """A Supported tag with its Score in [0, 1] for a Title.

    It is a Suggestion proper when its Score reaches the Score cut-off; the same type carries the
    Top tags below the cut-off.
    """

    tag: str
    score: float


SuggestionList = tuple[Suggestion, ...]
"""Suggestions for one Title, ranked by descending Score; at most five entries, possibly none."""


@dataclass(frozen=True, slots=True)
class TopTags:
    """The Top tags of one Title, split at the Score cut-off that was applied.

    Both lists are ranked by descending Score, ties broken by Tag name; they are disjoint and
    every Suggestion outranks every Top tag below the cut-off.
    """

    score_cutoff: float
    suggestions: SuggestionList
    """The Suggestion list: the Top tags whose Score reaches ``score_cutoff``."""
    below_cutoff: tuple[Suggestion, ...]
    """The Top tags whose Score is below ``score_cutoff``."""

    @property
    def top_tags(self) -> tuple[Suggestion, ...]:
        """Every Top tag, in rank order."""
        return self.suggestions + self.below_cutoff
