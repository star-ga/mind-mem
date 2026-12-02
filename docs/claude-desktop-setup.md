# Claude Desktop Setup Guide

Step-by-step guide to connect MIND-Mem to Claude Desktop as an MCP server.

## Prerequisites

- [Claude Desktop](https://claude.ai/desktop) installed
- Python 3.10+
- `fastmcp` installed: `pip install fastmcp`

## Step 1: Initialize a workspace

```bash
# Create a workspace in your project directory
python3 -m mind_mem.init_workspace /path/to/your/workspace
```

This creates the directory tree, the template files and `mind-mem.json`.

## Step 2: Configure Claude Desktop

Edit Claude Desktop's config file (create it if it doesn't exist): `~/Library/Application Support/Claude/claude_desktop_config.json` on macOS, `~/.config/Claude/claude_desktop_config.json` on Linux. These are the paths `./install.sh --claude-desktop` writes.

```json
{
  "mcpServers": {
    "mind-mem": {
      "command": "python3",
      "args": ["/path/to/mind-mem/mcp_server.py"],
      "env": {
        "MIND_MEM_WORKSPACE": "/path/to/your/workspace"
      }
    }
  }
}
```

Replace both paths with your actual paths.

## Step 3: Restart Claude Desktop

Quit and reopen Claude Desktop. The MIND-Mem server will start automatically.

## Step 4: Verify

In Claude Desktop, you should now see MIND-Mem tools available:

- **recall** — Search memory with BM25
- **propose_update** — Propose new decisions/tasks
- **scan** — Run integrity scan
- **hybrid_search** — BM25+Vector+RRF fusion search
- **intent_classify** — Classify query intent
- ...and many more (108 distinct tools / 102 registrations, plus 8 resources)

## Step 5: Test

Ask Claude:

> "Use the recall tool to search for 'authentication'"

If the workspace is empty, you'll get "No results found" — that's correct.

## Available Resources

Claude Desktop can also read these resources directly:

| Resource         | URI                            |
| ---------------- | ------------------------------ |
| Active decisions | `mind-mem://decisions`         |
| All tasks        | `mind-mem://tasks`             |
| Entities         | `mind-mem://entities/projects` |
| Health summary   | `mind-mem://health`            |
| Search results   | `mind-mem://recall/your-query` |
| Shared ledger    | `mind-mem://ledger`            |
| Mesh status      | `mind-mem://mesh_status`       |

## Troubleshooting

| Problem                                  | Solution                                                                 |
| ---------------------------------------- | ------------------------------------------------------------------------ |
| Server doesn't appear in Claude Desktop  | Check the config JSON syntax. Restart Claude Desktop.                    |
| "No module named 'fastmcp'"              | Run `pip install fastmcp` in the Python environment Claude Desktop uses. |
| "MIND_MEM_WORKSPACE not set"             | Add the `env` block to your config.                                      |
| Tools fail with "No mind-mem.json found" | Run `init_workspace.py` on your workspace first.                         |

## HTTP Transport (Remote)

For remote or multi-client setups:

```bash
MIND_MEM_WORKSPACE=/path/to/workspace \
MIND_MEM_TOKEN=your-secret \
python3 mcp_server.py --transport http --port 8765
```

Then configure Claude Desktop to use the HTTP endpoint instead of stdio.
