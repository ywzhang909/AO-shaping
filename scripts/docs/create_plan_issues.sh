#!/usr/bin/env bash
# Create GitHub issues for plan/manifest items not yet bound to a live issue, then
# write the real number back into docs/dev/plans/issue_manifest.json.
#
# WHY THIS EXISTS: gh auth was invalid when the 2026-12-06 docs reorg was planned,
# so plans could not bind real issues at authoring time. This script closes that
# gap in one idempotent pass once credentials are restored. See reorg_plan_20261206.md §3.
#
# Two item classes need a NEW issue (binding in {none, exploration}); a third
# (binding=="multi") already cites existing issues, so we only LIST it and let an
# operator pick the purpose issue -- never auto-create a duplicate. exploration items
# carry no plan file (file==null); their purpose lives in title+src, not a docs body.
#
# SAFE BY DEFAULT: dry-run unless --execute. Skips items already created.
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
MANIFEST="${REPO_ROOT}/docs/dev/plans/issue_manifest.json"
EXECUTE=0
[[ "${1:-}" == "--execute" ]] && EXECUTE=1

command -v gh >/dev/null || { echo "gh not found"; exit 1; }
command -v jq >/dev/null || { echo "jq not found"; exit 1; }
if [[ $EXECUTE -eq 1 ]]; then
  gh auth status >/dev/null 2>&1 || { echo "gh not authenticated; run 'gh auth login'"; exit 1; }
fi

mapfile -t TODO < <(jq -r '.plans | to_entries[]
  | select((.value.binding=="none" or .value.binding=="exploration") and .value.issue==0 and .value.created==false)
  | .key' "$MANIFEST")

echo "Multi-issue items (operator picks purpose issue; NOT auto-created):"
jq -r '.plans[] | select(.binding=="multi") | "  [multi] \(.file) cites \(.cites|join(","))"' "$MANIFEST" || true
echo

if [[ ${#TODO[@]} -eq 0 ]]; then
  echo "No 'none'/'exploration' items need a brand-new issue. Manifest fully bound or awaiting manual 'multi' resolution."
  exit 0
fi

echo "Items needing an issue:"
for i in "${TODO[@]}"; do
  jq -r ".plans[$i] | \"  [\(.kind)] \(.title)  (\(.file // .src))\"" "$MANIFEST"
done

if [[ $EXECUTE -eq 0 ]]; then
  echo; echo "DRY RUN. Re-run with --execute to create issues."
  exit 0
fi

TMP="$(mktemp)"
for i in "${TODO[@]}"; do
  title="$(jq -r ".plans[$i].title" "$MANIFEST")"
  file="$(jq -r ".plans[$i].file // empty" "$MANIFEST")"
  src="$(jq -r ".plans[$i].src // empty" "$MANIFEST")"
  kind="$(jq -r ".plans[$i].kind" "$MANIFEST")"
  labels="$(jq -r ".plans[$i].labels | join(\",\")" "$MANIFEST")"
  body="$(jq -r --arg src "$src" --arg file "$file" \
    '.body_summary // (if $file=="null" or $file=="" then "探索目的 / 采集目的见来源：\($src)。" else "采集目的与判据见计划正文 docs/dev/plans/\($file)。" end)' "$MANIFEST")"
  echo "+ gh issue create ($kind): ${title}"
  url="$(gh issue create --title "$title" --body "$body" --label "$labels")"
  num="$(gh issue view "$url" --json number --jq .number 2>/dev/null || echo "${url##*/}")"
  jq --argjson idx "$i" --argjson num "$num" \
     '.plans[$idx].issue=$num | .plans[$idx].created=true' \
     "$MANIFEST" > "$TMP" && mv "$TMP" "$MANIFEST"
  if [[ -n "$file" ]]; then
    echo "  -> created #${num}; add issue header to report/<domain>/logs/plans/${file}"
  else
    echo "  -> created #${num}; exploration item, add back-link in ${src}"
  fi
done
echo "Done. Commit issue_manifest.json and any edited plan/source headers."
