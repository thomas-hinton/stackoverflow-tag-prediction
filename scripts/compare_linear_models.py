"""Compare logistic regression with a linear SVM and Naive Bayes on the Linear tagger's features.

Supporting evidence for the choice of logistic regression in the comparison report. Every model
gets the Linear tagger's TF-IDF features (word and character n-grams, from ``config.toml``), one
binary model per Supported tag, the same frozen split, and a Score cut-off tuned on validation
through the full Suggestion policy. Printed per model, on the test split: micro-F1, macro-F1,
P@1, R@5, and the calibration of its Scores: expected calibration error (10 equal-width bins,
lower is better) over every (Question, Supported tag) pair, then only over the pairs scored at
least 0.1, where the Score cut-off decides. Most pairs are negatives scored near 0 by every
model, so the first figure hides what the second shows.

The linear SVM has no probabilities: its decision values go through a sigmoid, which keeps the
ranking but is not a calibrated probability. That is the point being made.

    uv run python scripts/compare_linear_models.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from so_tagger.config import load_config
from so_tagger.dataset import read_questions
from so_tagger.evaluation import SCORE_CUTOFF_GRID, compute_metrics, true_tag_matrix


def calibration_error(scores: Any, true: Any, bins: int = 10, floor: float = 0.0) -> float:
    """Expected calibration error of the Scores at or above ``floor``."""
    scores, true = scores.ravel(), true.ravel().astype(float)
    kept = scores >= floor
    scores, true = scores[kept], true[kept]
    edges = np.linspace(0, 1, bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        inside = (scores >= low) & ((scores < high) if high < 1 else (scores <= high))
        if inside.any():
            error += inside.mean() * abs(scores[inside].mean() - true[inside].mean())
    return float(error)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    args = parser.parse_args()

    project = load_config(args.config)
    settings = project.linear_tagger
    train = read_questions(args.splits_dir / "train.jsonl")
    validation = read_questions(args.splits_dir / "validation.jsonl")
    test = read_questions(args.splits_dir / "test.jsonl")
    tags = sorted({tag for question in train for tag in question.tags})

    tfidf = {"min_df": settings.min_df, "sublinear_tf": settings.sublinear_tf}
    features = FeatureUnion(
        [
            (
                "words",
                TfidfVectorizer(
                    ngram_range=settings.word_ngram_range, token_pattern=r"(?u)\b\w+\b", **tfidf
                ),
            ),
            (
                "characters",
                TfidfVectorizer(analyzer="char_wb", ngram_range=settings.char_ngram_range, **tfidf),
            ),
        ]
    )
    x_train = features.fit_transform([q.title for q in train])
    x_validation = features.transform([q.title for q in validation])
    x_test = features.transform([q.title for q in test])
    y_train = true_tag_matrix(train, tags).astype(int)
    true_validation = true_tag_matrix(validation, tags)
    true_test = true_tag_matrix(test, tags)

    models: dict[str, Any] = {
        "Logistic regression (the Linear tagger)": LogisticRegression(
            C=settings.C,
            class_weight=settings.class_weight,
            max_iter=settings.max_iter,
            solver="liblinear",
            random_state=project.seed,
        ),
        "Linear SVM (sigmoid of decision values)": LinearSVC(
            C=1.0, class_weight=settings.class_weight, random_state=project.seed
        ),
        "Complement Naive Bayes": ComplementNB(alpha=0.3),
    }

    print(
        "| Model | Score cut-off | micro-F1 | macro-F1 | P@1 | R@5 "
        "| Calibration error, all pairs | Calibration error, Scores >= 0.1 |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, model in models.items():
        classifier = OneVsRestClassifier(model).fit(x_train, y_train)

        def scores(x: Any, classifier: Any = classifier) -> Any:
            if hasattr(classifier, "predict_proba"):
                return np.asarray(classifier.predict_proba(x), dtype=np.float64)
            return 1 / (1 + np.exp(-np.asarray(classifier.decision_function(x))))

        validation_scores = scores(x_validation)
        cutoff = max(
            SCORE_CUTOFF_GRID,
            key=lambda c: (
                compute_metrics(validation_scores, true_validation, tags, c).micro_f1,
                -c,
            ),
        )
        test_scores = scores(x_test)
        metrics = compute_metrics(test_scores, true_test, tags, cutoff)
        print(
            f"| {name} | {cutoff:.2f} | {metrics.micro_f1:.3f} | {metrics.macro_f1:.3f} "
            f"| {metrics.precision_at_k['1']:.3f} | {metrics.recall_at_k['5']:.3f} "
            f"| {calibration_error(test_scores, true_test):.3f} "
            f"| {calibration_error(test_scores, true_test, floor=0.1):.3f} |"
        )


if __name__ == "__main__":
    main()
