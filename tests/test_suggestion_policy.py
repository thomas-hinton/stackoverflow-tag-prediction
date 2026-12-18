import pytest

from so_tagger.domain import Suggestion, TopTags
from so_tagger.suggestion_policy import apply_suggestion_policy, rank_top_tags


def test_top_tags_at_or_above_the_cutoff_are_suggestions_the_rest_are_below_it() -> None:
    scores = {"python": 0.9, "json": 0.5, "sql": 0.49, "css": 0.1}

    top = rank_top_tags(scores, score_cutoff=0.5)

    assert top == TopTags(
        score_cutoff=0.5,
        suggestions=(Suggestion("python", 0.9), Suggestion("json", 0.5)),
        below_cutoff=(Suggestion("sql", 0.49), Suggestion("css", 0.1)),
    )


def test_no_suggestion_when_no_top_tag_reaches_the_cutoff() -> None:
    scores = {"python": 0.2, "json": 0.3, "sql": 0.1}

    top = rank_top_tags(scores, score_cutoff=0.8)

    assert top.suggestions == ()
    assert top.below_cutoff == (
        Suggestion("json", 0.3),
        Suggestion("python", 0.2),
        Suggestion("sql", 0.1),
    )


def test_the_top_tags_are_the_five_best_whatever_the_cutoff() -> None:
    scores = {f"tag{i}": 0.9 - i / 100 for i in range(8)}

    for cutoff in (0.0, 0.88, 1.0):
        top = rank_top_tags(scores, score_cutoff=cutoff)
        assert [s.tag for s in (*top.suggestions, *top.below_cutoff)] == [
            "tag0",
            "tag1",
            "tag2",
            "tag3",
            "tag4",
        ]


def test_a_cutoff_of_zero_suggests_every_top_tag() -> None:
    top = rank_top_tags({"python": 0.0, "json": 0.3}, score_cutoff=0.0)

    assert [s.tag for s in top.suggestions] == ["json", "python"]
    assert top.below_cutoff == ()


def test_breaks_score_ties_by_tag_name_in_both_lists() -> None:
    scores = {"sql": 0.7, "css": 0.7, "python": 0.7, "java": 0.2, "c": 0.2}

    top = rank_top_tags(scores, score_cutoff=0.5)

    assert [s.tag for s in top.suggestions] == ["css", "python", "sql"]
    assert [s.tag for s in top.below_cutoff] == ["c", "java"]


def test_rejects_empty_scores() -> None:
    with pytest.raises(ValueError, match="at least one"):
        rank_top_tags({}, score_cutoff=0.5)


@pytest.mark.parametrize("cutoff", [-0.1, 1.1, float("nan")])
def test_rejects_a_cutoff_outside_the_unit_range(cutoff: float) -> None:
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        rank_top_tags({"python": 0.5}, score_cutoff=cutoff)


def test_evaluation_still_keeps_the_single_best_tag_when_none_passes_the_cutoff() -> None:
    scores = {"python": 0.2, "json": 0.3, "sql": 0.1}

    suggestions = apply_suggestion_policy(scores, score_cutoff=0.8)

    assert suggestions == (Suggestion("json", 0.3),)


def test_evaluation_keeps_the_suggestions_of_the_top_tags() -> None:
    scores = {"python": 0.9, "json": 0.5, "sql": 0.49, "css": 0.1}

    assert apply_suggestion_policy(scores, score_cutoff=0.5) == (
        Suggestion("python", 0.9),
        Suggestion("json", 0.5),
    )
