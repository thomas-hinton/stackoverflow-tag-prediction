#!/usr/bin/env bash
# Bring the generated blocks of the documentation in step with a Release, in one command:
#
#   scripts/refresh_report.sh vX.Y.Z
#
# Downloads the Release's metrics files to docs/report-data/vX.Y.Z/, then runs `so-tagger docs`,
# which rewrites the generated blocks of the comparison report (docs/report.md), the README and
# the operations guide, and redraws the charts in docs/images/report/. Needs `gh` (authenticated)
# and the `docs` dependency group. Run from the repository root. The hand-written prose of the
# report still has to be reread against the new figures.
set -euo pipefail

release_tag="${1:?usage: scripts/refresh_report.sh vX.Y.Z}"
data_dir="docs/report-data/${release_tag}"

gh release download "${release_tag}" --pattern '*-metrics.json' --dir "${data_dir}" --clobber
uv run --group docs so-tagger docs --release-tag "${release_tag}" \
  --metrics "${data_dir}/linear-metrics.json" --metrics "${data_dir}/transformer-metrics.json"
