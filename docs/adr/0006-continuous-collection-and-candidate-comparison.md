# Questions are collected continuously; a Candidate must not be worse than the Production release

> **Amended by [ADR 0008](0008-append-only-split.md)**: the Candidate's test split extends the Production release's, so the Production release is no longer scored on Questions it was trained on.

The dataset grows (#33, #34): new Questions are **collected continuously from the StackExchange API**, **appended** to the raw dataset and **deduplicated** by post id. Collection **walks back in time**, from the oldest Question already in the dataset, and keeps only Questions with a **minimum vote score**, so that the Tag distribution stays close to the current one and low-quality noise stays out. The collection window is derived from the dataset itself, so no other state is stored.

Each new dataset gives a **Candidate**: both Taggers trained once on it, with its split regenerated and frozen per Release ([ADR 0005](0005-split-frozen-per-release.md)). The Candidate is published only if, **on top of the existing absolute quality-gate floors**, every Tagger kind is **not worse than the Production release's** (the latest published Release, the one deployed): both are evaluated on the **Candidate's new test split**, with micro-F1 computed **over the Candidate's Supported tags**, and the Candidate passes when its micro-F1 ≥ the Production release's - a **tolerance** (0.01, in `config.toml`) that absorbs run-to-run noise. A Supported tag the Production release does not know scores nothing for it, since it can never suggest that Tag: the comparison reflects what users would get. One regressing Tagger blocks the whole Release, because a Release always holds both. `so-tagger compare` implements the rule; its output is documented in [docs/metrics.md](../metrics.md#comparison-file-schema_version-1).

The cost is that the floors alone no longer decide: a Candidate that clears its floors can still be rejected, and since the Transformer tagger's score moves by up to 0.022 between hosted runners, an unlucky run may need a rerun.

## Considered Options

- **Replacing the dataset on each run**: rejected, because the dataset would not grow, and the Taggers would forget everything learned from earlier Questions.
- **A test split frozen forever**: rejected for the reasons in [ADR 0005](0005-split-frozen-per-release.md): it would cover the Tag distribution less and less, and could not test Supported tags that appear later.
- **Training twice, on the pull request branch and again on `main` after merging**: rejected, because the Transformer tagger trains for up to hours on CPU, and the Release would hold Taggers other than the ones that were compared. The Candidate is trained once and published as trained.
- **Comparing only on the Tags both sides support**: rejected, because it would hide what the Candidate gains (new Supported tags) and the Production release's inability to suggest them, so it would not measure what users get.
