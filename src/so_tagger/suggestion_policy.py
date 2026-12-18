"""The Suggestion policy: how per-Tag Scores become Top tags and a Suggestion list.

It is a pure function with no knowledge of any model, shared by every Tagger. It never forces a
Suggestion: when no Top tag reaches the Score cut-off, the Suggestion list is empty. Evaluation
adds its own rule on top, at least one Suggestion per Title (``so_tagger.evaluation``).
"""

import math
from collections.abc import Mapping

from so_tagger.domain import Suggestion, TopTags

TOP_TAGS = 5
"""Number of Top tags, hence the most Suggestions a Title can get."""


def check_score_cutoff(score_cutoff: float) -> float:
    """Return ``score_cutoff`` if it lies in [0, 1], else raise ``ValueError``."""
    if math.isnan(score_cutoff) or not 0.0 <= score_cutoff <= 1.0:
        raise ValueError(f"The Score cut-off must be in [0, 1], got {score_cutoff}.")
    return score_cutoff


def apply_suggestion_policy(scores: Mapping[str, float], score_cutoff: float) -> TopTags:
    """Rank Tags by descending Score, keep the five best and suggest those reaching the cut-off.

    Ties are broken by Tag name so the result is deterministic.
    """
    if not scores:
        raise ValueError("The Suggestion policy needs Scores for at least one Tag.")
    check_score_cutoff(score_cutoff)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:TOP_TAGS]
    top = tuple(Suggestion(tag, float(score)) for tag, score in ranked)
    passing = sum(1 for suggestion in top if suggestion.score >= score_cutoff)
    return TopTags(score_cutoff=score_cutoff, suggestions=top[:passing], below_cutoff=top[passing:])
