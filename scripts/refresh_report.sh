#!/usr/bin/env bash
# Regenerate the figures of the comparison report (docs/report.md) from a Release, in one command:
#
#   scripts/refresh_report.sh vX.Y.Z
#
# Downloads the Release's metrics files to docs/report-data/vX.Y.Z/, rewrites the generated block
# of the report with `so-tagger report-tables` and the charts in docs/images/report/ with
# `so-tagger report-charts`. Needs `gh` (authenticated) and the `docs` dependency group. Run from
# the repository root. The prose of the report still has to be reread against the new figures.
set -euo pipefail

release_tag="${1:?usage: scripts/refresh_report.sh vX.Y.Z}"
data_dir="docs/report-data/${release_tag}"
metrics=(--metrics "${data_dir}/linear-metrics.json" --metrics "${data_dir}/transformer-metrics.json")

gh release download "${release_tag}" --pattern '*-metrics.json' --dir "${data_dir}" --clobber
uv run so-tagger report-tables --release-tag "${release_tag}" --into docs/report.md "${metrics[@]}"
uv run --group docs so-tagger report-charts "${metrics[@]}"
