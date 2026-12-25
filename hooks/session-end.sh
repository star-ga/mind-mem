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
  # tr: Python on Windows ends a line with CR LF, and "true" with a CR is not "true"
  read -r AUTO INGEST < <( (MIND_MEM_CONFIG="$CONFIG" python3 -P -c "
import json, os
try:
    d = json.load(open(os.environ['MIND_MEM_CONFIG']))
    auto = 'true' if d.get('auto_capture', True) else 'false'
    ingest = 'true' if d.get('auto_ingest', {}).get('enabled', False) else 'false'
    print(auto, ingest)
except Exception:
    print('true false')
" 2>/dev/null || echo "true false") | tr -d '\r')
  if [ "$AUTO" = "false" ]; then
    exit 0
  fi
fi

# Run capture — log errors to stderr but don't fail the hook
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
python3 -P -m mind_mem.capture "$WS" || echo "mind-mem: capture failed (non-fatal)" >&2

# Auto-ingest pipeline: transcript scan + session summary (backgrounded, non-blocking)
if [ "$INGEST" = "true" ]; then
  # The transcript of this session, as the client names it on stdin. No name: no transcript is read, never one of another session.
  TRANSCRIPT=""
  if [ ! -t 0 ]; then
    TRANSCRIPT=$( (python3 -P -c "
import json, sys
try:
    path = json.load(sys.stdin).get('transcript_path')
    print(path if isinstance(path, str) and path.endswith('.jsonl') else '')
except Exception:
    print('')
" 2>/dev/null || true) | tr -d '\r')
  fi
  if [ -n "$TRANSCRIPT" ] && [ -f "$TRANSCRIPT" ]; then
    # Run transcript capture (backgrounded, non-fatal)
    (python3 -P -m mind_mem.transcript_capture "$WS" --transcript "$TRANSCRIPT" 2>&1 \
      || echo "mind-mem: transcript_capture failed (non-fatal)" >&2) &

    # Run session summarizer (backgrounded, non-fatal)
    (python3 -P -m mind_mem.session_summarizer "$WS" --transcript "$TRANSCRIPT" 2>&1 \
      || echo "mind-mem: session_summarizer failed (non-fatal)" >&2) &
  else
    echo "mind-mem: no transcript named for this session; transcript capture skipped" >&2
  fi
fi
