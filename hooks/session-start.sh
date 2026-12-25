#!/usr/bin/env bash
# mind-mem SessionStart hook — prints health summary for context injection
set -euo pipefail
PYTHONPATH="$(printf '%s' "${PYTHONPATH:-}" | awk 'BEGIN { RS = ":" } /^\// { printf "%s%s", s, $0; s = ":" }')"; export PYTHONPATH  # only absolute entries: an empty or relative entry is read from the cwd (rule of mind_mem.module_spawn)

WS="${MIND_MEM_WORKSPACE:-.}"
STATE="$WS/memory/intel-state.json"
CONFIG="$WS/mind-mem.json"

# A relative path is a path of the folder that the session runs in: read it only when the user took that folder as a workspace.
case "$WS" in
  /* | [A-Za-z]:[\\/]*) ;;
  *) if [ -e "$STATE" ] || [ -e "$CONFIG" ]; then python3 -P -m mind_mem.mm_cli trust --check "$WS" || exit 0; fi ;;
esac

# `auto_recall` is the documented switch for this hook: "show recall context
# automatically on session start". It shipped in DEFAULT_CONFIG and in the
# config tables of README.md and docs/configuration.md, and NOTHING read it —
# an operator who set it to false silenced nothing and was told otherwise by
# two documents. Read here rather than deleted: the setting is wanted, it was
# simply never wired, and "no reader" is a statement about wiring, not worth.
# Default true, so a workspace with no config behaves exactly as before.
# Pass paths via env vars to prevent injection from paths with special chars.
if [ -f "$CONFIG" ]; then
  RECALL=$( (MIND_MEM_CONFIG="$CONFIG" python3 -P -c "
import json, os
try:
    d = json.load(open(os.environ['MIND_MEM_CONFIG']))
    print('true' if d.get('auto_recall', True) else 'false')
except Exception:
    print('true')
" 2>/dev/null || echo "true") | tr -d '\r')
  if [ "$RECALL" = "false" ]; then
    exit 0
  fi
fi

if [ ! -f "$STATE" ]; then
  echo "SessionStart:compact mind-mem not initialized. Run: mind-mem-init"
  exit 0
fi

# Parse JSON with python3 (robust, no jq dependency). The state file is data of the
# workspace: only a known mode, a date and a count go into the context of the agent.
MIND_MEM_STATE="$STATE" python3 -P -c "
import json, os, re

DATE = r'\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}([.]\d{1,9})?)?(Z|[+-]\d{2}:?\d{2})?)?'
MODES = ('detect_only', 'propose', 'enforce')

def shown(state):
    mode = state.get('self_correcting_mode', state.get('governance_mode'))
    yield mode if mode in MODES else 'unknown'
    last = state.get('last_scan') or 'never'
    yield last if last == 'never' or (isinstance(last, str) and re.fullmatch(DATE, last, re.ASCII)) else 'unknown'
    counters = state.get('counters', {})
    count = counters.get('contradictions_open', 0) if isinstance(counters, dict) else None
    yield count if type(count) is int and count >= 0 else 'unknown'

try:
    values = list(shown(json.load(open(os.environ['MIND_MEM_STATE'], encoding='utf-8'))))
except Exception:
    values = ['unknown'] * 3
print('SessionStart:compact mind-mem health: mode={} last_scan={} contradictions={}'.format(*values))
"
