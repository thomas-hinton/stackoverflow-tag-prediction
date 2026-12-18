"""The Suggestion policy: how per-Tag Scores become Top tags and a Suggestion list.

It is a pure function with no knowledge of any model, shared by every Tagger. Serving applies
``rank_top_tags``: the Suggestion list holds the Top tags that reach the Score cut-off, and may
be empty. Evaluation and tuning apply ``apply_suggestion_policy``, which still keeps at least
one Suggestion per Title so that metrics stay comparable across Releases (ADR 0007).
"""

import math
from collections.abc import Mapping

from so_tagger.domain import Suggestion, SuggestionList, TopTags

N_TOP_TAGS = 5
"""How many Top tags a Title gets, when the Tagger supports that many Tags."""
MIN_SUGGESTIONS = 1
"""The fewest Suggestions per Title that evaluation and tuning count (ADR 0007)."""
MAX_SUGGESTIONS = N_TOP_TAGS


def rank_top_tags(scores: Mapping[str, float], score_cutoff: float) -> TopTags:
    """Rank Tags by descending Score, keep the five best and split them at the cut-off.

    Ties are broken by Tag name so the result is deterministic. A Top tag is a Suggestion if
    and only if its Score reaches ``score_cutoff``, so no Suggestion is forced.
    """
    if not scores:
        raise ValueError("The Suggestion policy needs Scores for at least one Tag.")
    if math.isnan(score_cutoff) or not 0.0 <= score_cutoff <= 1.0:
        raise ValueError(f"The Score cut-off must be in [0, 1], got {score_cutoff}.")

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:N_TOP_TAGS]
    top = [Suggestion(tag, float(score)) for tag, score in ranked]
    passing = sum(1 for suggestion in top if suggestion.score >= score_cutoff)
    return TopTags(
        score_cutoff=score_cutoff,
        suggestions=tuple(top[:passing]),
        below_cutoff=tuple(top[passing:]),
    )


def apply_suggestion_policy(scores: Mapping[str, float], score_cutoff: float) -> SuggestionList:
    """The Suggestions that evaluation counts: those of ``rank_top_tags``, never fewer than one.

    When no Top tag reaches the cut-off, the best-ranked Top tag is kept, as evaluation, tuning
    and the Quality gate have always measured.
    """
    top = rank_top_tags(scores, score_cutoff)
    if len(top.suggestions) >= MIN_SUGGESTIONS:
        return top.suggestions
    return top.below_cutoff[:MIN_SUGGESTIONS]
