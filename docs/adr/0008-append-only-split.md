# The split is append-only

> **Note (#58)**: the pipeline's dry run commits nothing, so it hands its grown data and Split to the train block as an artifact. The check below is the same: the Split is regenerated from the Production release's tag and compared with the one handed over instead of the committed one. No Release comes from such a run.

Since [ADR 0005](0005-split-frozen-per-release.md), the Split was redrawn on the whole grown dataset at each Release, so the new test split held Questions the Production release was **trained on**, and the comparison of [ADR 0006](0006-continuous-collection-and-candidate-comparison.md) favoured the Production release. On the pipeline's dry run (#72, 200 Questions collected), **535 of the 643** Questions of the new test split were in v1.3.0's training or validation split: v1.3.0 scored 0.8631 test micro-F1 with its Linear tagger and 0.7684 with its Transformer tagger, against about 0.51 on its own test split, so no Candidate (0.5442 and 0.5308) could ever be published.

The Split of a Release now **extends the Previous split**, the Split of the Production release (the latest published Release), instead of redrawing it:

- Every Question of the Previous split still in the prepared dataset **keeps its set**. A Question that left the prepared dataset (it lost its last Supported tag) leaves its set.
- Questions absent from the Previous split are **new**, an old Question that gained a Supported tag included, and only they are assigned. Their set sizes follow the configured ratios applied to the new Questions. Which new Question goes where follows the iterative stratification of [ADR 0004](0004-iteratively-stratified-frozen-split.md), but each Tag's wanted count per set is computed **over the whole prepared dataset**, minus what the set already holds, so that new Questions compensate the imbalance of old ones (for example a Tag that became Supported while its old Questions sat mostly in validation and test).
- **Training coverage rule**: once new Questions are assigned, for each Supported tag still absent from the training set, the validation Question with that Tag and the smallest id moves to train (one Question per Tag, deterministic). The test set is never touched: if a Supported tag is only in the test set, `split` fails.

The new test split is therefore the previous one plus new Questions, none of which the Production release has seen, and both sides of a comparison are scored on the same Questions, many of them. The Split depends only on the Previous split, the raw dataset and `config.toml`, with no random choice outside the seeded generator, so it is still reproducible byte for byte. `so-tagger split --previous-split DIR` implements it; without the option the whole Split is drawn, as before, which is what a repository with no Release at all does. The CT train block reads the Previous split from the Production release's tag (`git archive <tag> data/splits`), regenerates the Split and refuses to train if it differs from the committed one; [docs/operations.md](../operations.md#regenerating-the-split) gives the commands.

The cost is that the sets drift from the configured ratios and from an even Tag distribution as old Questions leave, and that a Supported tag carried only by test Questions blocks the Release until more Questions carrying it are collected.

## Considered Options

- **Scoring the Production release only on the test Questions it never saw** (108 on the run above): rejected, because it is too noisy, and the two sides would no longer be scored on the same Questions.
- **Reading the Previous split implicitly from `data/splits/`**: rejected, because the CT reproducibility check would then regenerate the committed Split from itself and always pass, even on a Split edited by hand.
- **Failing when a Supported tag is absent from training, with no fallback**: rejected, because it is a dead end: the only remedy, moving a Question by hand, breaks the reproducibility check.
- **Not supporting such a Tag for that Release**: rejected, because it would couple `split` and `prepare` and change the Supported tag definition of [ADR 0003](0003-supported-tag-frequency-cutoff.md).
- **Recording the Previous split's tag in a committed file**: rejected, because the rule "the Production release at training time" is enough, and a file editable in the pull request would itself need checking.
