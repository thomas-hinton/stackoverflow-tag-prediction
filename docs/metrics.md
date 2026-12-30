# Score cut-off tuning and the metrics file

How a Tagger's Score cut-off is chosen, and the schema of the metrics file that `evaluate`
writes. The quality gate, the Release workflow and the report rely on this schema: change it
only by bumping `schema_version`.

The quality gate (`so-tagger gate`) reads `metrics.micro_f1` of a test-split metrics file, and
the Release notes (`so-tagger release-notes`) are generated from the same file.

Both steps go through the Tagger contract only (batch Scores, Supported tags, Score cut-off and
the shared Suggestion policy), in `src/so_tagger/evaluation.py`. Every Tagger kind is tuned and
measured the same way.

## Score cut-off tuning

`train` tunes the Score cut-off right after fitting, on the **validation** split:

1. Score every validation Question once.
2. For each candidate cut-off from 0.01 to 0.99 in steps of 0.01, apply the full Suggestion
   policy (cut-off, at least 1, at most 5 Suggestions) and compute micro-F1 against the true
   Supported tags.
3. Keep the cut-off with the highest micro-F1. **Ties go to the smallest cut-off.**

![Validation micro-F1, micro-precision and micro-recall of the Linear tagger for every Score cut-off from 0.01 to 0.99; precision rises and recall falls as the cut-off grows, and micro-F1 peaks at 0.523 at the chosen cut-off 0.45, where the two curves cross.](images/cutoff-tuning.png)

*Look at the dashed line: micro-F1 peaks at 0.45, where precision and recall cross; above it
F1 stays nearly flat because the at-least-1 rule keeps one Suggestion per Question.*
Regenerate with `uv run --group explore python scripts/plot_cutoff_tuning.py`.

The chosen `score_cutoff` and its `validation_micro_f1` are saved in the Tagger's
`metadata.json`, and `suggest` uses that cut-off. The test split is never passed to `train`; a
test proves that `train` gives the same cut-off when `test.jsonl` is replaced with garbage.

## Running an evaluation

```bash
uv run so-tagger evaluate                       # artifacts/linear on the test split
uv run so-tagger evaluate --tagger-dir DIR --split validation --output metrics/val.json
```

The default output is `metrics/<tagger>-<split>.json` (the `metrics/` folder is not committed).

## Metrics file schema (`schema_version` 1)

A single JSON object:

| Key | Type | Meaning |
| --- | --- | --- |
| `schema_version` | int | `1`. Bumped on any breaking change to this schema. |
| `tagger` | string | Tagger kind, e.g. `"linear"`. |
| `split` | string | Split evaluated: `"test"` (default), `"validation"` or `"train"`. |
| `metrics` | object | The measured values, see below. |
| `conventions` | object | Plain-English rules used to compute `metrics` (averaging, zero division, `@k`). |
| `score_cutoff` | float | The Tagger's tuned Score cut-off. |
| `validation_micro_f1` | float | micro-F1 reached by that cut-off on the validation split. |
| `frequency_cutoff` | int | Supported tag frequency cut-off the data was prepared with ([ADR 0003](adr/0003-supported-tag-frequency-cutoff.md)). |
| `n_supported_tags` | int | Number of Supported tags of the Tagger. |
| `split_sizes` | object | Questions per split: `train` and `validation` (from training) plus the evaluated split. |
| `hyperparameters` | object | The Tagger's section of `config.toml` at training time. |
| `seed` | int | The project seed at training time. |
| `training_seconds` | float or null | Wall-clock time of training plus tuning; null when unknown. |
| `training_details` | object | What the Tagger kind recorded about its training beyond the hyperparameters; `{}` for the Linear tagger. For the Transformer tagger: `max_length` (tokens), `best_epoch` (the epoch kept), `epochs_run` and `history` (per epoch: `epoch`, `loss`, `validation_micro_f1`, `elapsed_seconds`). Added without a schema bump: it is a new key, nothing existing changed. |
| `git_commit` | string or null | Commit checked out when `evaluate` ran; null outside a git checkout. |
| `package_version` | string | `so-tagger` version that ran `evaluate`. |
| `tagger_package_version` | string | `so-tagger` version that trained the Tagger. |
| `tagger_created_at` | string | ISO 8601 UTC time the Tagger was trained. |
| `created_at` | string | ISO 8601 UTC time the metrics file was written. |

`metrics` holds:

| Key | Type | Meaning |
| --- | --- | --- |
| `micro_f1`, `micro_precision`, `micro_recall` | float | Over every (Question, Supported tag) decision of the Suggestion lists. |
| `macro_f1` | float | Unweighted mean of the per-Tag F1 over **all** Supported tags. |
| `precision_at_k`, `recall_at_k` | object | Keys `"1"`, `"3"`, `"5"`. On the Score ranking, independent of the cut-off. |
| `mean_suggestions_per_question` | float | Average length of the Suggestion lists, between 1 and 5. |
| `per_tag` | object | One entry per Supported tag: `precision`, `recall`, `f1` (floats) and `support` (int, true Questions in the split). |

Conventions:

- **Predicted Tags** are the Suggestion list at the Tuned cut-off, never empty: when no Top tag
  reaches it, the best-ranked Top tag is counted, unlike in the API, which forces no Suggestion
  ([ADR 0007](adr/0007-caller-chosen-score-cutoff-with-no-minimum.md)).
- **Zero division counts as 0**, never as an error: a Tag that is never suggested has precision
  0, and a Tag with no true and no predicted example has F1 0 and still counts in `macro_f1`.
- **P@k** = |top-k ∩ true| / k and **R@k** = |top-k ∩ true| / |true|, each averaged over
  Questions. P@5 stays divided by 5 even when a Question has fewer true Tags.
- True Tags are the Question's Supported tags; every evaluated Question has at least one.

All values are in [0, 1] except `support`, `mean_suggestions_per_question`, sizes, counts and
durations.

## Comparison file (`schema_version` 1)

`so-tagger compare` checks that a **Candidate** is not worse than the **Production release**
([ADR 0006](adr/0006-continuous-collection-and-candidate-comparison.md)). It evaluates both
Taggers of each kind on the Candidate's test split with `evaluate_tagger`, so micro-F1 means
exactly what it means in the metrics file, with one difference: it is computed over the
**Candidate's Supported tags**. A Supported tag the Production release does not know is never
suggested by it, so it scores nothing for it; a Tag only the Production release supports is
outside the measure, and a Suggestion of it is ignored.

```bash
uv run so-tagger compare --production-dir production   # artifacts/<kind> against production/<kind>
uv run so-tagger compare --production-dir production --tagger linear
```

Each directory holds one Tagger directory per kind, named after it (`linear/`, `transformer/`).
A kind passes when the Candidate's micro-F1 ≥ the Production release's - `[comparison]
tolerance` (`config.toml`); the comparison passes only when every kind compared passes, since a
Release holds both. It exits with code 1 and one line per regressing Tagger otherwise. It does
not replace the quality gate: the absolute floors are checked by `gate`. A crash also exits with
code 1: `so-tagger outcome` tells the two apart by reading the comparison file
([outcome of a pipeline run](operations.md#outcome-of-a-pipeline-run)).

It writes `metrics/comparison.json` (`--output`) and `metrics/comparison.md` (`--table`), and
prints the Markdown table, ready for a run summary, a pull request comment or Release notes.
Both files are written whatever the verdict. The JSON file is a single object:

| Key | Type | Meaning |
| --- | --- | --- |
| `schema_version` | int | `1`. Bumped on any breaking change to this schema. |
| `passed` | bool | True when every Tagger kind passes. |
| `tolerance` | float | `[comparison] tolerance` of the configuration. |
| `split` | string | Always `"test"`: the Candidate's test split. |
| `n_test_questions` | int | Questions of that test split. |
| `candidate`, `production` | object | Each side: `version` (Release tag recorded in its Taggers, `dev` when not packaged), `n_supported_tags` and `n_questions` (train plus validation Questions its Taggers were trained and tuned on). |
| `supported_tags` | object | `added` (Supported tags of the Candidate only) and `removed` (of the Production release only), sorted lists. |
| `taggers` | object | One entry per Tagger kind: `candidate_micro_f1`, `production_micro_f1`, `difference` (Candidate - Production release), `tolerance` and `passed`. |
| `git_commit` | string or null | Commit checked out when `compare` ran; null outside a git checkout. |
| `package_version` | string | `so-tagger` version that ran `compare`. |
| `created_at` | string | ISO 8601 UTC time the comparison file was written. |

The Taggers of one side must share their version and Supported tags, and the Candidate's must
be those of the prepared data (`--prepared-dir`); `compare` refuses to run otherwise.

## Data statistics file (`schema_version` 1)

`so-tagger collect --data-stats <file>` also writes how much one collection grew the raw dataset,
once the Questions are appended. The pipeline writes it to `metrics/data-stats.json` and
`so-tagger release-notes --data-stats` reads it, next to the comparison file, to show the raw
Questions before and after in the Data section of the Release notes. A collection that appends
nothing fails and writes no file.

```bash
uv run so-tagger collect --count 200 --data-stats metrics/data-stats.json
```

The file is a single object:

| Key | Type | Meaning |
| --- | --- | --- |
| `schema_version` | int | `1`. Bumped on any breaking change to this schema. |
| `raw_questions_before` | int | Questions in the raw dataset before the collection. |
| `raw_questions_after` | int | Questions in the raw dataset after it. |
| `questions_requested` | int | Questions asked for (`--count`, or `default_questions` of `[collection]`). |
| `questions_collected` | int | Questions returned with at least the minimum score, including those the dataset already held. |
| `questions_appended` | int | Questions appended to the raw dataset. |

They are the numbers of `collect`'s report (`Asked for 1000 Questions: 1003 collected, 980
appended, 23 already in the dataset.`):

```json
{
  "schema_version": 1,
  "raw_questions_before": 4200,
  "raw_questions_after": 5180,
  "questions_requested": 1000,
  "questions_collected": 1003,
  "questions_appended": 980
}
```

## Results on the test split

The results of the released Taggers (v1.0.0), with per-Tag tables and charts, are in the
[comparison report](report.md#6-results). Below is the first run of each Tagger on the frozen
split (615 test Questions, 86 Supported tags), on a laptop, with the default `config.toml`:

| Tagger | Score cut-off (validation micro-F1) | micro-F1 | macro-F1 | P@1 | P@3 | R@5 | Suggestions per Question | Training |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Linear | 0.45 (0.523) | 0.509 | **0.463** | **0.611** | 0.306 | 0.694 | 1.47 | 10 s |
| Transformer | 0.25 (0.527) | 0.509 | 0.359 | 0.605 | **0.315** | **0.710** | 1.33 | 25 min, 10 epochs kept of 10 |

The Transformer tagger ranks Tags slightly better (P@3, R@5) but neglects rare Tags (macro-F1);
its training time is on a 12-thread laptop CPU.

![Validation micro-F1 of the Transformer tagger after each of its 10 training epochs, against the Linear tagger's validation micro-F1 of 0.523 as a dashed line; the Transformer sits near 0.13 for epochs 1 and 2, jumps to 0.35 at epoch 3, then climbs slowly to 0.527 at epoch 10, crossing the Linear line only at epoch 9.](images/training-curve.png)

*Look at the last epochs: the Transformer only just passes the Linear tagger at epoch 9 and is
still rising slightly at epoch 10, so the epoch kept is the last one run.*
Regenerate with `uv run --group explore python scripts/plot_training_curve.py`.
