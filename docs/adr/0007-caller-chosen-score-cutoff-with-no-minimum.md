# Serving applies a caller-chosen Score cut-off with no minimum; evaluation keeps the Tuned cut-off with at least one Suggestion

`POST /suggest` (#77) lets the caller choose the **Score cut-off** of a request, in [0, 1]; when the caller chooses none, the Tagger's **Tuned cut-off** applies. The answer always carries the five **Top tags**, split into `suggestions` (Score at or above the Score cut-off) and `below_cutoff` (the others). A Top tag is a Suggestion **if and only if** its Score reaches the Score cut-off, so **serving forces no Suggestion**: the Suggestion list is empty when no Top tag reaches the Score cut-off. Until then, the Suggestion policy always kept at least the best-ranked Tag.

**Evaluation, Score cut-off tuning and the Quality gate do not change**: they still score each Tagger at its Tuned cut-off, with at least one Suggestion per Title. `rank_top_tags` in `so_tagger/suggestion_policy.py` is the serving rule; `apply_suggestion_policy` and its batch form in `so_tagger/evaluation.py` are the evaluation rule, built on it.

The trade-off: micro-F1, the Tuned cut-offs and the Quality-gate floors stay comparable across Releases, before and after this change, and with the Production release in a Candidate comparison ([ADR 0006](0006-continuous-collection-and-candidate-comparison.md)). The cost is two rules instead of one: on a Title where no Top tag reaches the Tuned cut-off, the metrics count one Suggestion that the API does not return.

## Considered Options

- **No minimum in evaluation either**: rejected, because a Title with no Suggestion would lower recall, the Tuned cut-offs could move, and every metric, floor and comparison with an earlier Release would have to be re-baselined, with no Candidate able to be compared fairly with a Production release measured under the old rule.
- **Keep at least one Suggestion when serving**: rejected, because a caller who chooses a strict Score cut-off would get a Tag that does not reach it, silently relaxing their choice; the best Top tag is still returned, in `below_cutoff`.
- **Evaluate at every Score cut-off a caller may choose**: rejected, because evaluation measures the Tagger as tuned; the other Score cut-offs are the caller's choice, and the tuning curve in [docs/metrics.md](../metrics.md) already shows how micro-F1 moves with the Score cut-off.
