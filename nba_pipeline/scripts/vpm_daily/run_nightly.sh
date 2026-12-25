#!/bin/bash
# Build today's VPM board from R2 and publish it if every gate passes.
set -euo pipefail
PIPE=/Users/russ/Documents/Codex/basketball/nba/research/rapm/nba_pipeline
PY=$PIPE/../.venv/bin/python
TAG=$(TZ=America/Los_Angeles date +%Y%m%d)
LOG=$PIPE/logs/vpm_daily; mkdir -p "$LOG"
exec >>"$LOG/$TAG.log" 2>&1
notify_failure() {
  local code=$?
  if [ "$code" -ne 0 ]; then
    echo "== FAILED ($code) $(date)"
    /usr/bin/osascript -e "display notification \"Log: logs/vpm_daily/$TAG.log\" with title \"VPM nightly failed\"" || true
  fi
}
trap notify_failure EXIT
echo "== start $(date)"
cd "$PIPE"
"$PY" scripts/vpm_daily/run_vpm_daily.py
"$PY" scripts/vpm_daily/publish_vpm_preview.py "results/estimated_skills/current_refresh_${TAG}_sq_v1/supabase_preview.json" --publish
"$PY" scripts/vpm_daily/prune_stages.py --keep 3

# The preview publisher also exits zero on quiet nights without a readback.
RUNNER_PATH="$PIPE/results/v4_impact/runner-path"
if [[ -f "$RUNNER_PATH" ]]; then
  if [[ ! -f "results/estimated_skills/current_refresh_${TAG}_sq_v1/preview_publication.json" ]]; then
    echo "== No preview readback for $TAG. Skipping local impact refresh."
  else
    DBR=$(<"$RUNNER_PATH")
    if [[ "$DBR" != /* || "$DBR" == *$'\n'* || ! -f "$DBR/scripts/nba-impact/refresh.py" ]]; then
      echo "Expected one absolute Databallr checkout path in $RUNNER_PATH" >&2
      exit 1
    fi
    WS=$PIPE
    while [[ "$WS" != / && ! -f "$WS/WORKSPACE.yaml" ]]; do
      WS=$(dirname "$WS")
    done
    NEXT=$("$WS/bin/ws" path nbarapm_next)
    export PATH="$HOME/.bun/bin:$PATH"
    refresh=("$PY" "$DBR/scripts/nba-impact/refresh.py" "$PIPE"
      --as-of "${TAG:0:4}-${TAG:4:2}-${TAG:6:2}" --next "$NEXT")
    # Missing means local only. Python validates and pins the destination
    # before fitting and checks it again before the current-season handoff.
    TARGET_FILE="$PIPE/results/v4_impact/publish-target"
    if [[ -e "$TARGET_FILE" || -L "$TARGET_FILE" ]]; then
      refresh+=(--publish-target-file "$TARGET_FILE")
    fi
    echo "== Refreshing Databallr impact packs for $TAG"
    "${refresh[@]}"
  fi
fi
echo "== done $(date)"
