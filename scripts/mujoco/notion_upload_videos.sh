#!/usr/bin/env bash
# Upload local .mp4 videos to a Notion page and nest each as a video block under the
# first block whose plain text contains the anchor (same mechanism as the daily-report
# image uploader, but for video blocks). Needs NOTION_TOKEN, curl, jq.
# Usage: notion_upload_videos.sh <page_id> <anchor> <video> <caption> [<anchor> <video> <caption> ...]
set -uo pipefail
API="https://api.notion.com/v1"; NV="2026-03-11"
[ -n "${NOTION_TOKEN:-}" ] || { echo "NOTION_TOKEN not set" >&2; exit 1; }
page_id="$1"; shift
auth=(-H "Authorization: Bearer $NOTION_TOKEN" -H "Notion-Version: $NV")
index="$(mktemp -t notion_block_index.XXXXXX)"   # small NDJSON index; left in the temp dir
fetch() {
  local parent="$1" cursor="" body url cid
  while :; do
    url="$API/blocks/$parent/children?page_size=100"; [ -n "$cursor" ] && url="$url&start_cursor=$cursor"
    body="$(curl -sS "${auth[@]}" "$url")"
    [ "$(jq -r '.object // empty' <<<"$body")" = "error" ] && { echo "list failed: $(jq -rc '.message' <<<"$body")" >&2; exit 1; }
    jq -c '.results[] | {id, text: ((.[.type].rich_text // []) | map(.plain_text) | join(""))}' <<<"$body" >> "$index"
    for cid in $(jq -r '.results[] | select(.has_children == true and .type != "table") | .id' <<<"$body"); do fetch "$cid"; done
    [ "$(jq -r '.has_more' <<<"$body")" = "true" ] || break
    cursor="$(jq -r '.next_cursor' <<<"$body")"
  done
}
fetch "$page_id"
ok=0; bad=0
while [ "$#" -ge 3 ]; do
  anchor="$1"; vid="$2"; cap="$3"; shift 3; name="$(basename "$vid")"
  aid="$(jq -rs --arg a "$anchor" '[.[] | select(.text | contains($a))][0].id // empty' "$index")"
  [ -n "$aid" ] || { echo "anchor not found ('$anchor') for $name — SKIPPED" >&2; bad=$((bad+1)); continue; }
  created="$(curl -sS "${auth[@]}" -H "Content-Type: application/json" -X POST "$API/file_uploads" -d "$(jq -n --arg f "$name" '{filename:$f,content_type:"video/mp4"}')")"
  uid="$(jq -r '.id // empty' <<<"$created")"
  [ -n "$uid" ] || { echo "create failed for $name: $(jq -rc '.message//.' <<<"$created")" >&2; bad=$((bad+1)); continue; }
  sent="$(curl -sS "${auth[@]}" -X POST "$API/file_uploads/$uid/send" -F "file=@\"$vid\";type=video/mp4")"
  [ "$(jq -r '.status // empty' <<<"$sent")" = "uploaded" ] || { echo "send failed for $name: $(jq -rc '.message//.' <<<"$sent")" >&2; bad=$((bad+1)); continue; }
  block="$(jq -n --arg id "$uid" --arg cap "$cap" '{type:"video",video:{type:"file_upload",file_upload:{id:$id},caption:[{type:"text",text:{content:$cap}}]}}')"
  resp="$(curl -sS "${auth[@]}" -H "Content-Type: application/json" -X PATCH "$API/blocks/$aid/children" -d "$(jq -n --argjson b "$block" '{children:[$b]}')")"
  if [ "$(jq -r '.object // empty' <<<"$resp")" = "error" ]; then echo "insert failed for $name: $(jq -rc '.message//.' <<<"$resp")" >&2; bad=$((bad+1)); continue; fi
  ok=$((ok+1)); echo "inserted $name (nested under $aid)"
done
echo "done ($ok inserted, $bad skipped/failed)"; [ "$bad" -eq 0 ]
