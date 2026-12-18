"""Measure the two Taggers of a Release side by side for the comparison report.

Prints Markdown for ``docs/report.md``:

Suggestion lists are those evaluation counts: each Tagger at its Tuned cut-off, with at least one
Suggestion per Title, so they match the metrics.

1. the qualitative comparison: both Suggestion lists, with Scores, for hand-picked Titles;
2. inference latency per Title, for each Tagger, with the method used;
3. disagreements on the test split: how often the Suggestion lists differ and by how many Tags,
   and a few test Questions where exactly one Tagger finds the true Tags, for the error analysis.

Run from the repository root on the Tagger directories of a Release (extracted archives):

    uv run --extra transformer python scripts/compare_taggers.py \
        --linear-dir DIR --transformer-dir DIR

Latency method: one Title at a time through ``Tagger.suggest`` (the same call as the API),
in process, after 20 warm-up calls; each of the 615 test Titles is suggested once per round
and the median and 95th percentile are taken over 3 rounds. PyTorch uses ``--torch-threads``
threads (default 2, as in the CT workflow and a small container).
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections import Counter
from pathlib import Path

from so_tagger.dataset import read_questions
from so_tagger.domain import Question, SuggestionList
from so_tagger.evaluation import evaluated_suggestions
from so_tagger.taggers import Tagger, load_tagger

TITLES = (
    "How do I parse JSON in Python?",
    "Center a div horizontally with CSS",
    "Best way to store passwords in a MySQL database from PHP",
    "NullPointerException when iterating over an ArrayList",
    "How to merge two branches without losing history?",
    "Converting a string to a DateTime in C#",
    "Why is my program slow?",
    "Window does not repaint after resize",
    "What is the best recipe for chocolate cake?",
    "Comment lire un fichier texte ligne par ligne en Java ?",
)
"""Hand-picked Titles: clear ones, ambiguous ones, an off-topic one and a non-English one."""

WARM_UP = 20
ROUNDS = 3


def suggestions_cell(suggestions: SuggestionList) -> str:
    return "<br>".join(f"`{s.tag}` {s.score:.2f}" for s in suggestions)


def qualitative(linear: Tagger, transformer: Tagger) -> list[str]:
    lines = [
        "| Title | Linear tagger | Transformer tagger |",
        "| --- | --- | --- |",
    ]
    for title in TITLES:
        lines.append(
            f"| {title} | {suggestions_cell(evaluated_suggestions(linear.suggest(title)))} "
            f"| {suggestions_cell(evaluated_suggestions(transformer.suggest(title)))} |"
        )
    return lines


def latency_ms(tagger: Tagger, titles: list[str]) -> tuple[float, float]:
    for title in titles[:WARM_UP]:
        tagger.suggest(title)
    timings: list[float] = []
    for _ in range(ROUNDS):
        for title in titles:
            start = time.perf_counter()
            tagger.suggest(title)
            timings.append((time.perf_counter() - start) * 1000)
    timings.sort()
    return statistics.median(timings), timings[int(0.95 * len(timings)) - 1]


def size_mb(directory: Path) -> float:
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file()) / 1e6


def disagreements(linear: Tagger, transformer: Tagger, questions: list[Question]) -> list[str]:
    differ = 0
    by_size: Counter[int] = Counter()
    only_linear: list[str] = []
    only_transformer: list[str] = []
    for question in questions:
        true_tags = set(question.tags) & set(linear.supported_tags)
        linear_list = evaluated_suggestions(linear.suggest(question.title))
        transformer_list = evaluated_suggestions(transformer.suggest(question.title))
        linear_tags = {s.tag for s in linear_list}
        transformer_tags = {s.tag for s in transformer_list}
        if linear_tags != transformer_tags:
            differ += 1
            by_size[len(linear_tags ^ transformer_tags)] += 1
        row = (
            f"| {question.title} | {', '.join(f'`{t}`' for t in sorted(true_tags))} "
            f"| {suggestions_cell(linear_list)} | {suggestions_cell(transformer_list)} |"
        )
        if linear_tags == true_tags and not transformer_tags & true_tags:
            only_linear.append(row)
        elif transformer_tags == true_tags and not linear_tags & true_tags:
            only_transformer.append(row)
    header = [
        "| Test Title | True Supported tags | Linear tagger | Transformer tagger |",
        "| --- | --- | --- | --- |",
    ]
    return [
        f"Suggestion lists differ on {differ} of {len(questions)} test Questions.",
        "By number of Tags in only one of the two lists: "
        + ", ".join(f"{size}: {count}" for size, count in sorted(by_size.items()))
        + ".",
        f"Exactly right for the Linear tagger only, Transformer fully wrong: {len(only_linear)}.",
        f"Exactly right for the Transformer tagger only, Linear fully wrong: "
        f"{len(only_transformer)}.",
        "",
        "Linear right, Transformer wrong (first 6):",
        "",
        *header,
        *only_linear[:6],
        "",
        "Transformer right, Linear wrong (first 6):",
        "",
        *header,
        *only_transformer[:6],
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--linear-dir", type=Path, required=True)
    parser.add_argument("--transformer-dir", type=Path, required=True)
    parser.add_argument("--test", type=Path, default=Path("data/splits/test.jsonl"))
    parser.add_argument("--torch-threads", type=int, default=2)
    args = parser.parse_args()

    import torch

    torch.set_num_threads(args.torch_threads)
    linear = load_tagger(args.linear_dir, kind="linear")
    transformer = load_tagger(args.transformer_dir, kind="transformer")
    questions = read_questions(args.test)
    titles = [question.title for question in questions]

    print(f"Taggers: linear {linear.metadata.version}, transformer {transformer.metadata.version}")
    print("\n## Qualitative comparison\n")
    print("\n".join(qualitative(linear, transformer)))
    print("\n## Latency and footprint\n")
    print(f"PyTorch threads: {args.torch_threads}")
    print("| Tagger | Median latency per Title | 95th percentile | Tagger directory |")
    print("| --- | --- | --- | --- |")
    for name, tagger, directory in (
        ("Linear", linear, args.linear_dir),
        ("Transformer", transformer, args.transformer_dir),
    ):
        median, p95 = latency_ms(tagger, titles)
        print(f"| {name} | {median:.1f} ms | {p95:.1f} ms | {size_mb(directory):.0f} MB |")
    print("\n## Disagreements on the test split\n")
    print("\n".join(disagreements(linear, transformer, questions)))


if __name__ == "__main__":
    main()
