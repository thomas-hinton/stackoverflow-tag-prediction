import pytest

from so_tagger.domain import Suggestion, TopTags
from so_tagger.suggestion_policy import apply_suggestion_policy


def test_splits_the_top_tags_at_the_score_cutoff_ranked_by_descending_score() -> None:
    scores = {"python": 0.9, "json": 0.5, "sql": 0.49, "css": 0.1}

    top_tags = apply_suggestion_policy(scores, score_cutoff=0.5)

    assert top_tags == TopTags(
        score_cutoff=0.5,
        suggestions=(Suggestion("python", 0.9), Suggestion("json", 0.5)),
        below_cutoff=(Suggestion("sql", 0.49), Suggestion("css", 0.1)),
    )


def test_suggests_nothing_when_no_top_tag_reaches_the_score_cutoff() -> None:
    scores = {"python": 0.2, "json": 0.3, "sql": 0.1}

    top_tags = apply_suggestion_policy(scores, score_cutoff=0.8)

    assert top_tags.suggestions == ()
    assert top_tags.below_cutoff == (
        Suggestion("json", 0.3),
        Suggestion("python", 0.2),
        Suggestion("sql", 0.1),
    )


def test_keeps_the_five_best_tags_whatever_the_score_cutoff() -> None:
    scores = {f"tag{i}": 0.9 - i / 100 for i in range(8)}

    everything = apply_suggestion_policy(scores, score_cutoff=0.0)
    nothing = apply_suggestion_policy(scores, score_cutoff=1.0)
    best_five = ["tag0", "tag1", "tag2", "tag3", "tag4"]

    assert [s.tag for s in everything.suggestions] == best_five
    assert everything.below_cutoff == ()
    assert nothing.suggestions == ()
    assert [s.tag for s in nothing.below_cutoff] == best_five


def test_a_score_equal_to_the_score_cutoff_is_a_suggestion() -> None:
    top_tags = apply_suggestion_policy({"python": 1.0, "json": 0.99}, score_cutoff=1.0)

    assert top_tags.suggestions == (Suggestion("python", 1.0),)
    assert top_tags.below_cutoff == (Suggestion("json", 0.99),)


def test_breaks_score_ties_by_tag_name_in_both_lists() -> None:
    scores = {"sql": 0.7, "css": 0.7, "python": 0.7, "java": 0.2, "c": 0.2}

    top_tags = apply_suggestion_policy(scores, score_cutoff=0.5)

    assert [s.tag for s in top_tags.suggestions] == ["css", "python", "sql"]
    assert [s.tag for s in top_tags.below_cutoff] == ["c", "java"]


def test_the_top_tags_are_both_lists_in_rank_order() -> None:
    scores = {"python": 0.9, "json": 0.5, "sql": 0.49}

    top_tags = apply_suggestion_policy(scores, score_cutoff=0.5)

    assert [s.tag for s in top_tags.top_tags] == ["python", "json", "sql"]


@pytest.mark.parametrize("cutoff", [-0.1, 1.1, float("nan")])
def test_rejects_a_score_cutoff_outside_the_unit_range(cutoff: float) -> None:
    with pytest.raises(ValueError, match=r"Score cut-off must be in \[0, 1\]"):
        apply_suggestion_policy({"python": 0.9}, score_cutoff=cutoff)


def test_rejects_empty_scores() -> None:
    with pytest.raises(ValueError, match="at least one"):
        apply_suggestion_policy({}, score_cutoff=0.5)
