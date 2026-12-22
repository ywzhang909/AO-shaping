#!/usr/bin/env bash
# Read-only blast-radius report for the gated reorg (see report/software-infra/logs/archive/reorg_plan_20261206.md).
# For every file the move-planner would relocate -- phase A: agent_notes_*; phase B: the
# data-collection preregs/checklists from issue_manifest.json (exploration srcs are NOT
# relocatable, so excluded) -- grep the repo for inbound references and split them:
#   FUNCTIONAL = a line that actually OPENs / reads / globs the path  -> would break behaviour
#   PROSE      = markdown links + docstring / note: / command= / comment mentions -> correctness only
# A reference counts as FUNCTIONAL only when its line matches a real open call, NOT merely
# because it lives in a .py file: prereg/agent_notes paths appear widely as prose inside Python
# string literals and comments and do not affect behaviour (verified: 0 code opens a docs/dev path).
# This script only reads; it moves nothing and edits nothing.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
MANIFEST="docs/dev/plans/issue_manifest.json"
OPEN_RE='(open\(|\.read_text|\.read_bytes|Path\([^)]*docs/dev|glob\([^)]*(agent_notes|prereg|checklist)|(ROOT|REPO)[^)]*docs/dev/[^)]*\.(md|py))'

phase1=$(for d in 1103 1105 1106 1108 1115 1116 1117 1118 1119 1120 1121 1122 1123 1127 1128 1129 1203 1204; do echo "agent_notes_2026${d}"; done)
phase2=$(jq -r '.plans[] | select(.kind!="exploration") | .src' "$MANIFEST" 2>/dev/null | xargs -r -n1 basename | sed 's/\.md$//')

p1_fn=0; p1_pr=0; p2_fn=0; p2_pr=0

echo "### PHASE A (agent_notes) inbound refs ###"
while IFS= read -r b; do
  [ -z "$b" ] && continue
  refs=$(grep -rnF "$b" --include=*.md --include=*.py --include=*.yml --include=*.toml . 2>/dev/null | grep -v "/${b}.md:" | grep -v __pycache__ || true)
  [ -z "$refs" ] && continue
  fn=$(printf '%s\n' "$refs" | grep -E "$OPEN_RE" || true)
  pr=$(printf '%s\n' "$refs" | grep -vE "$OPEN_RE" || true)
  if [ -n "$fn" ]; then echo "  [A FUNCTIONAL] $b:"; printf '%s\n' "$fn" | sed 's/^/      /'; fi
  [ -n "$fn" ] && p1_fn=$((p1_fn + $(printf '%s\n' "$fn" | grep -c .)))
  [ -n "$pr" ] && p1_pr=$((p1_pr + $(printf '%s\n' "$pr" | grep -c .)))
done < <(printf '%s\n' "$phase1")

echo "### PHASE B (data-collection preregs/checklist -> plans/) inbound refs ###"
while IFS= read -r b; do
  [ -z "$b" ] && continue
  refs=$(grep -rnF "$b" --include=*.md --include=*.py --include=*.yml --include=*.toml . 2>/dev/null | grep -v "/${b}.md:" | grep -v __pycache__ || true)
  [ -z "$refs" ] && continue
  fn=$(printf '%s\n' "$refs" | grep -E "$OPEN_RE" || true)
  pr=$(printf '%s\n' "$refs" | grep -vE "$OPEN_RE" || true)
  if [ -n "$fn" ]; then echo "  [B FUNCTIONAL] $b:"; printf '%s\n' "$fn" | sed 's/^/      /'; fi
  [ -n "$fn" ] && p2_fn=$((p2_fn + $(printf '%s\n' "$fn" | grep -c .)))
  [ -n "$pr" ] && p2_pr=$((p2_pr + $(printf '%s\n' "$pr" | grep -c .)))
done < <(printf '%s\n' "$phase2")

echo
echo "=== BLAST RADIUS (functional = path actually opened by code) ==="
printf "  phase A: %d functional, %d prose\n" "$p1_fn" "$p1_pr"
printf "  phase B: %d functional, %d prose\n" "$p2_fn" "$p2_pr"
echo "  If both functional counts are 0: the git mv touches NO code behaviour -- only markdown"
echo "  links and prose string-mentions need updating (correctness, not breakage)."
