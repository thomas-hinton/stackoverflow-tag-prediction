#!/usr/bin/env bash
# Live demo of the local API, for a presentation. Start the API in a first terminal, then run
# this script in a second one:
#
#   docker compose up                 # or: uv run so-tagger serve
#   scripts/demo_api.sh [BASE_URL]    # BASE_URL defaults to http://127.0.0.1:8000
#
# Prints GET /health, then POST /suggest with the Linear tagger and the Transformer tagger for
# three example Titles (clear, ambiguous, off-topic), each call headed by one line and its JSON
# indented. A Tagger that is not loaded gets one "not loaded" line and the demo carries on.
# Needs only curl and Python 3 (standard library).
set -euo pipefail

base_url="${1:-http://127.0.0.1:8000}"
base_url="${base_url%/}"

titles=(
  "How do I parse JSON in Python?"            # clear: a technology is named
  "Why does my loop never stop?"              # ambiguous: no technology named
  "What is the best recipe for banana bread?" # off-topic
)

body_file="$(mktemp)"
trap 'rm -f "${body_file}"' EXIT

unreachable() {
  echo "The API is unreachable at ${base_url}." >&2
  echo "Start it with \`docker compose up\` (or \`uv run so-tagger serve\`), then run this script again." >&2
  exit 1
}

# call METHOD PATH [JSON_BODY]: sends the request, leaves the body in $body_file and prints the
# HTTP status code.
call() {
  local args=(--silent --show-error --max-time 30 --output "${body_file}" --write-out '%{http_code}' -X "$1")
  if [[ $# -ge 3 ]]; then
    args+=(-H 'Content-Type: application/json' --data "$3")
  fi
  curl "${args[@]}" "${base_url}$2" 2>/dev/null || unreachable
}

# Indents the JSON body; prints it as is if it is not JSON.
print_body() {
  python3 -c '
import json, sys
text = open(sys.argv[1], encoding="utf-8").read()
try:
    print(json.dumps(json.loads(text), indent=2, ensure_ascii=False))
except ValueError:
    print(text)
' "${body_file}"
}

heading() {
  printf '\n=== %s\n' "$1"
}

heading "GET /health: which Taggers are loaded, their version and their number of Supported tags"
call GET /health >/dev/null
print_body

for tagger in linear transformer; do
  for title in "${titles[@]}"; do
    heading "POST /suggest with the ${tagger} tagger: \"${title}\""
    request="$(python3 -c 'import json, sys; print(json.dumps({"title": sys.argv[1], "tagger": sys.argv[2]}))' "${title}" "${tagger}")"
    status="$(call POST /suggest "${request}")"
    if [[ "${status}" == 503 ]]; then
      echo "The ${tagger} tagger is not loaded on this server (503)."
    else
      print_body
    fi
  done
done
