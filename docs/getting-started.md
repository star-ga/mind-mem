# Getting Started

## Installation

```bash
pip install mind-mem
```

For development:

```bash
git clone https://github.com/star-ga/mind-mem.git
cd mind-mem
pip install -e ".[test]"
```

## Quick Start

### Initialize a Workspace

```python
from mind_mem.init_workspace import init

init("/path/to/workspace")
```

This creates the standard directory structure:
- `decisions/` — Active decisions and constraints
- `tasks/` — Task tracking
- `entities/` — People, projects, tools
- `memory/` — Daily logs
- `intelligence/` — Signals and analysis
- `summaries/` — Category summaries

### Add Memory Blocks

Add blocks to the files of the workspace, for example to `decisions/DECISIONS.md`:

```markdown
[D-20260201-001]
Date: 2026-02-01
Status: active
Scope: global
Statement: Use BM25F as the primary scoring algorithm
Rationale: It weighs each field of a block
Supersedes: none
Tags: architecture, scoring
Sources:
- design-review
```

### Search Memory

```python
from mind_mem._recall_core import recall

results = recall("/path/to/workspace", "scoring algorithm", limit=10)
for r in results:
    print(f"{r['_id']}: {r['excerpt'][:80]}")
```

### MCP Server

MIND-Mem includes an MCP server for integration with AI coding assistants.
First install the `[mcp]` extra so the `mind-mem-mcp` console script is
on `PATH`:

```bash
pipx install "mind-mem[mcp]"     # preferred (isolated venv)
# or: pip install --user "mind-mem[mcp]"
```

Then point your AI client at the console script:

```json
{
  "mcpServers": {
    "mind-mem": {
      "command": "mind-mem-mcp",
      "args": [],
      "env": {
        "MIND_MEM_WORKSPACE": "/path/to/workspace"
      }
    }
  }
}
```

For source checkouts, replace `"command": "mind-mem-mcp"` with
`"command": "python3", "args": ["/path/to/mind-mem/mcp_server.py"]`.

## Next Steps

- [Scoring System](scoring.md) — Understand how results are ranked
- [Architecture](architecture.md) — System design overview
- [API Reference](api-reference.md) — Full API documentation
- [Troubleshooting](troubleshooting.md) — Common issues and solutions
