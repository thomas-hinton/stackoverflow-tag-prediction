#!/usr/bin/env bash
# Live demo of the local API, for a presentation. Start the API in a first terminal, then run
# this script in a second one:
#
#   docker compose up                 # or: uv run so-tagger serve
#   scripts/demo_api.sh [BASE_URL]    # BASE_URL defaults to http://127.0.0.1:8000
#
# Prints GET /health, then POST /suggest with the Linear tagger and the Transformer tagger: three
# example Titles (clear, ambiguous, off-topic) at the Tagger's Tuned cut-off, then the ambiguous
# Title again at a chosen Score cut-off, lower, which turns more Top tags into Suggestions. Each
# call is headed by one line and its JSON indented. A Tagger that is not loaded gets one "not
# loaded" line and the demo carries on.
# Needs only curl and Python 3 (standard library).
set -euo pipefail

base_url="${1:-http://127.0.0.1:8000}"
base_url="${base_url%/}"

titles=(
  "How do I parse JSON in Python?"            # clear: a technology is named
  "Why does my loop never stop?"              # ambiguous: no technology named
  "What is the best recipe for banana bread?" # off-topic
)
chosen_title="${titles[1]}"
chosen_cutoff=0.2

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
  local args=(--silent --max-time 60 --output "${body_file}" --write-out '%{http_code}' -X "$1")
  if [[ $# -ge 3 ]]; then
    args+=(-H 'Content-Type: application/json' --data "$3")
  fi
  local code=0
  curl "${args[@]}" "${base_url}$2" || code=$?
  case "${code}" in
    0) ;;
    6 | 7) unreachable ;; # could not resolve the host, or could not connect
    28)
      echo "$1 $2 got no answer from ${base_url} within 60 seconds." >&2
      exit 1
      ;;
    *)
      echo "$1 $2 to ${base_url} failed (curl exit code ${code})." >&2
      exit 1
      ;;
  esac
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

# Called before its heading, so that an unreachable API prints its message alone.
status="$(call GET /health)"
heading "GET /health: which Taggers are loaded, their version and their number of Supported tags"
print_body
if [[ "${status}" == 503 ]]; then
  # The API answers 503 on /health when the default (linear) Tagger is not loaded.
  echo "GET /health answered 503: the linear tagger is not loaded on this server."
fi

# suggest TAGGER TITLE [SCORE_CUTOFF]: asks the Tagger for the Top tags of the Title, at the
# Score cut-off if one is given, at the Tagger's Tuned cut-off otherwise.
suggest() {
  local request status
  request="$(python3 -c '
import json, sys
request = {"title": sys.argv[1], "tagger": sys.argv[2]}
if len(sys.argv) > 3:
    request["score_cutoff"] = float(sys.argv[3])
print(json.dumps(request))
' "$2" "$1" "${@:3}")"
  status="$(call POST /suggest "${request}")"
  case "${status}" in
    200) print_body ;;
    # The API answers 503 for a Tagger that is not loaded.
    503) echo "The $1 tagger is not loaded on this server (503)." ;;
    # Not expected with the built-in Titles: show the status and the body as is.
    *)
      echo "Unexpected HTTP ${status}; response body:"
      cat "${body_file}"
      echo
      ;;
  esac
}

for tagger in linear transformer; do
  for title in "${titles[@]}"; do
    heading "POST /suggest with the ${tagger} tagger at its Tuned cut-off: \"${title}\""
    suggest "${tagger}" "${title}"
  done
  heading "POST /suggest with the ${tagger} tagger at Score cut-off ${chosen_cutoff}: \"${chosen_title}\""
  suggest "${tagger}" "${chosen_title}" "${chosen_cutoff}"
done
