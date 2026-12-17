{{! The notes of every Release, rendered by `so-tagger release-notes`.
    The only source of their layout: change it here, in a reviewed commit.
    The syntax is described in src/so_tagger/template.py; the names and the options that fill
    them are listed in docs/operations.md, "Release notes". }}
{{#release_tag}}
# {{release_tag}}

{{/release_tag}}
## {{taggers_title}}

Measured on the {{split}} split.

{{metrics_table}}

- **Supported tag frequency cut-off**: {{frequency_cutoff}} Questions ({{n_supported_tags}} Supported tags)
- **Dataset sizes**: {{dataset_sizes}} Questions
- **Commit**: {{commit}}
{{#run_url}}
- **Workflow run**: {{run_url}}
{{/run_url}}
{{#pull_request_url}}
- **Pull request**: {{pull_request_url}}
{{/pull_request_url}}
{{#quality_gate_table}}

## Quality gate

Each Tagger's test micro-F1 against the floor of its kind in `[quality_gate.min_test_micro_f1]`.

{{quality_gate_table}}
{{/quality_gate_table}}
{{#comparison}}

## Data

{{data_table}}

- **Supported tags added**: {{added_tags}}
- **Supported tags removed**: {{removed_tags}}

## This Release against the Production release ({{production_version}}): {{comparison_verdict}}

Test micro-F1 on this Release's {{n_test_questions}} test Questions, over its {{candidate_supported_tags}} Supported tags. A Tagger passes when it scores at least the Production release's micro-F1 minus the tolerance, {{tolerance}}.

{{comparison_table}}
{{/comparison}}
{{#images}}

## Images

{{images}}
{{/images}}
{{#demo_url}}

## Public demo

The Linear tagger of this Release is served at {{demo_url}}.
{{/demo_url}}
