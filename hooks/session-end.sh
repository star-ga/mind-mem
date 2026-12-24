#!/usr/bin/env bash
# mind-mem Stop hook — runs auto-capture if enabled
set -euo pipefail
PYTHONPATH="$(printf '%s' "${PYTHONPATH:-}" | awk 'BEGIN { RS = ":" } /^\// { printf "%s%s", s, $0; s = ":" }')"; export PYTHONPATH  # only absolute entries: an empty or relative entry is read from the cwd (rule of mind_mem.module_spawn)

WS="${MIND_MEM_WORKSPACE:-.}"
CONFIG="$WS/mind-mem.json"

# A relative path is a path of the folder that the session runs in: read it only when the user took that folder as a workspace.
case "$WS" in
  /* | [A-Za-z]:[\\/]*) ;;
  *) if [ -e "$CONFIG" ]; then python3 -P -m mind_mem.mm_cli trust --check "$WS" || exit 0; fi ;;
esac

# Check if auto_capture is enabled (use python3 for robust JSON parsing)
# Also check auto_ingest.enabled for the ingestion pipeline
# Pass path via env var to prevent injection from paths with special chars
AUTO="true"
INGEST="false"
if [ -f "$CONFIG" ]; then
  read -r AUTO INGEST < <(MIND_MEM_CONFIG="$CONFIG" python3 -P -c "
import json, os
try:
    d = json.load(open(os.environ['MIND_MEM_CONFIG']))
    auto = 'true' if d.get('auto_capture', True) else 'false'
    ingest = 'true' if d.get('auto_ingest', {}).get('enabled', False) else 'false'
    print(auto, ingest)
except Exception:
    print('true false')
" 2>/dev/null || echo "true false")
  if [ "$AUTO" = "false" ]; then
    exit 0
  fi
fi

# Run capture — log errors to stderr but don't fail the hook
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
python3 -P -m mind_mem.capture "$WS" || echo "mind-mem: capture failed (non-fatal)" >&2

# Auto-ingest pipeline: transcript scan + session summary (backgrounded, non-blocking)
if [ "$INGEST" = "true" ]; then
  CLAUDE_PROJECTS_DIR="$HOME/.claude/projects"
  if [ -d "$CLAUDE_PROJECTS_DIR" ]; then
    # Find most recently modified JSONL in ~/.claude/projects/ (within last 5 min)
    RECENT_JSONL=$(find "$CLAUDE_PROJECTS_DIR" -name '*.jsonl' -mmin -5 -printf '%T@\t%p\n' 2>/dev/null \
      | sort -rn | head -1 | cut -f2-)
    if [ -n "$RECENT_JSONL" ]; then
      # Run transcript capture (backgrounded, non-fatal)
      (python3 -P -m mind_mem.transcript_capture "$WS" --transcript "$RECENT_JSONL" 2>&1 \
        || echo "mind-mem: transcript_capture failed (non-fatal)" >&2) &

      # Run session summarizer (backgrounded, non-fatal)
      (python3 -P -m mind_mem.session_summarizer "$WS" --transcript "$RECENT_JSONL" 2>&1 \
        || echo "mind-mem: session_summarizer failed (non-fatal)" >&2) &
    fi
  fi
fi
