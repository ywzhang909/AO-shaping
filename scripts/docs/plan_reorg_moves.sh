#!/usr/bin/env bash
# Read-only planner for the docs reorg (see docs/dev/reorg_plan_20261206.md).
# Prints the EXACT `git mv` list for the two provenance-free phases and a preflight
# that flags any candidate whose basename has FUNCTIONAL (non-comment) code refs.
# It NEVER moves anything and never edits files: safe to run at any time.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
MANIFEST="docs/dev/plans/issue_manifest.json"

has_functional_ref() {
  local base="$1"
  grep -rnE "$base" scripts/ src/ tests/ conftest.py --include=*.py 2>/dev/null \
    | grep -v __pycache__ \
    | grep -vE ":[[:space:]]*#|:[[:space:]]*[A-Za-z_]+ = [\"']|print\(|\"\"\"|^[^:]+:[0-9]+:[[:space:]]+\*" \
    | grep -iE "Path\(|read_text|open\(|glob|REPO /|/ \"$base\"|\"docs/dev/$base" || true
}

echo "### PHASE 1 — agent_notes_* -> docs/logs/<domain>/  (provenance-free)"
declare -A DOM=(
  [1103]=adaptive-optics [1105]=adaptive-optics [1106]=adaptive-optics [1108]=adaptive-optics
  [1115]=beam-shaping [1116]=beam-shaping [1117]=beam-shaping [1118]=beam-shaping
  [1119]=device-calibration
  [1120]=beam-shaping [1121]=beam-shaping [1122]=beam-shaping [1123]=beam-shaping
  [1127]=beam-shaping [1128]=beam-shaping [1129]=beam-shaping
  [1203]=software-infra [1204]=software-infra
)
for d in "${!DOM[@]}"; do
  src="docs/dev/agent_notes_2026${d}.md"; dst="docs/logs/${DOM[$d]}/agent_notes_2026${d}.md"
  [ -f "$src" ] || { echo "# skip missing $src"; continue; }
  ref="$(has_functional_ref "agent_notes_2026${d}")"
  [ -n "$ref" ] && { echo "# WARN functional ref in $src:"; echo "$ref" | sed 's/^/#   /'; }
  echo "git mv \"$src\" \"$dst\""
done | sort -t/ -k4

echo
echo "### PHASE 2 — prereg/checklist (docs/dev) -> docs/dev/plans/  (issue_manifest.json, provenance-free)"
jq -r '.plans[] | select(.created==true or .binding=="none" or .binding=="multi") | .src as $s | .file as $f | "git mv \"\($s)\" \"docs/dev/plans/\($f)\""' "$MANIFEST" 2>/dev/null
echo
echo "### preflight for phase-2 sources (functional refs only)"
jq -r '.plans[].src' "$MANIFEST" 2>/dev/null | while read -r s; do
  [ -f "$s" ] || { echo "# (missing: $s)"; continue; }
  base="$(basename "$s" .md)"
  ref="$(has_functional_ref "$base")"
  [ -n "$ref" ] && { echo "# WARN $s:"; echo "$ref" | sed 's/^/#   /'; }
done
echo
echo "# NOTE: phases 3+ (report/ narratives) are NOT printed here: they need provenance.py::REPORTS"
echo "# re-keying and are handled separately. Do NOT pipe this output to bash -e without review."
