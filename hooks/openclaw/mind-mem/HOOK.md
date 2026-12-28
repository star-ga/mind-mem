---
name: MIND-Mem
description: "Memory OS health check on bootstrap + auto-capture on /new"
homepage: https://github.com/star-ga/mind-mem
metadata:
  { "openclaw": { "emoji": "🧠", "events": ["agent:bootstrap", "command:new"], "requires": { "bins": ["python3"] } } }
---
# Mind Mem

Memory + Immune System for OpenClaw agents. Injects health context on agent bootstrap and auto-captures session signals on `/new`.

## Events

- **agent:bootstrap**: Reads `intel-state.json` and pushes health summary into bootstrap context
- **command:new**: Runs the capture module of the installed package (`python3 -P -m mind_mem.capture`) to extract decision/task signals from the session, unless `auto_capture` is `false`

## Configuration

In `~/.openclaw/openclaw.json`:

```json
{
  "hooks": {
    "internal": {
      "entries": {
        "mind-mem": {
          "enabled": true,
          "env": {
            "MIND_MEM_WORKSPACE": "/path/to/your/workspace"
          }
        }
      }
    }
  }
}
```

`MIND_MEM_WORKSPACE` is an absolute path. Without one the hook does nothing.

## Install

```bash
# Copy hook to managed hooks directory
cp -r /path/to/mind-mem/hooks/openclaw/mind-mem ~/.openclaw/hooks/mind-mem

# Enable
openclaw hooks enable mind-mem
```

After an update of the package, run `mm install openclaw`. It replaces this copy with the hook of the installed package and keeps the old file as a backup.
