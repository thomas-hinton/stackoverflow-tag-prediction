# Serving applies a caller-chosen Score cut-off; evaluation keeps the Tuned cut-off

Each Tagger's Score cut-off is tuned on the validation split for the best micro-F1 (#76): that **Tuned cut-off** suits an average Title, not every caller. One caller wants only Tags it can trust, another wants a longer list to choose from. The Suggestion policy also forced at least one Suggestion, so a Title no Tag fits, such as an off-topic one, still got a Tag the Tagger did not believe in.

When serving, `POST /suggest` and `so-tagger suggest` therefore take an optional **Score cut-off chosen by the caller**, in [0, 1], and apply the Tuned cut-off when none is chosen. They always return the five **Top tags**, split in two lists: the Suggestions, whose Score reaches the Score cut-off, and the Top tags below it. The Suggestion policy **no longer forces a Suggestion**: the Suggestion list may be empty, and the Top tags below the cut-off show what came close. The answer echoes the Score cut-off applied, and the request log records it with its origin, tuned or chosen.

**Evaluation, tuning and the quality gate do not change**: they score each Tagger at its Tuned cut-off with **at least one Suggestion per Title**, the best Top tag standing in when none reaches the cut-off. The metrics stay comparable with every earlier Release, and the Tuned cut-off is still the one that maximises the measured micro-F1.

The cost is that the API can answer with no Suggestion at its Tuned cut-off, where evaluation would have counted one: a client that needs a Tag must read the Top tags below the cut-off. The metrics describe a Tagger at its Tuned cut-off only; a caller's own Score cut-off trades precision for recall in a way they do not measure, and the [cut-off tuning curve](../metrics.md#score-cut-off-tuning) is the guide to that trade.

## Considered Options

- **Dropping the minimum of one Suggestion in evaluation too**: rejected, because every metric of every earlier Release would move, the quality-gate floors and the Candidate comparison would need recalibrating, and the Tuned cut-off itself could change, all for a rule that only matters to callers.
- **Returning only the Suggestions, as before, with a caller-chosen Score cut-off**: rejected, because an empty answer would not tell a caller how far the best Tags were from the cut-off, and a caller exploring Score cut-offs would need one request per value.
- **Letting the caller choose the number of Top tags as well**: rejected for now: five is what the demo UI and the metrics (R@5) use, and no caller has asked for more.
