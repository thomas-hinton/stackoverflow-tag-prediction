# The split is frozen per Release, not once and for all

> **Amended by [ADR 0008](0008-append-only-split.md)**: the split is no longer redrawn on the whole dataset; each Release's split extends the split of the Production release, so that its test split holds no Question the Production release was trained on.

The raw dataset grows (#33, #34): new Questions are appended to it, so a split frozen once and for all would leave every new Question out of training and testing. The split is therefore **regenerated whenever the raw dataset changes**, and **frozen per Release**: it is committed together with the raw data it was made from, in the same commit, and each Release is trained and tested on the split of the commit it was published from. The iterative stratification of [ADR 0004](0004-iteratively-stratified-frozen-split.md) is unchanged, so every Release's split is still reproducible byte for byte from its commit's raw dataset and `config.toml`, and the CT train block still refuses to train when it is not.

The cost is that two Releases trained on different datasets are not tested on the same Questions: their committed metrics files cannot be compared directly. A comparison between Releases has to evaluate both on one split, the newer one.

## Considered Options

- **A test split frozen forever, new Questions going only to training and validation**: rejected, because the test split would stay at 15% of the original 4,609 Questions while the dataset grows, so it would cover the Tag distribution less and less, and Supported tags that appear after a dataset grows could not be tested at all.
- **Regenerating the split on each training run without committing it**: rejected, because a Release could then no longer be traced back to the exact Questions it was tested on.
