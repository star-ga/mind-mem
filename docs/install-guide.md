# Installation guide — every step + every option

End-to-end setup for `mind-mem` from `pip install` to running local
LLM, wired into every supported CLI. Three tiers: **Quick** (working in
3 commands), **Recommended** (working with local LLM in 5 commands),
**Full** (Postgres backend + every option).

---

## TL;DR — three commands

```bash
pip install "mind-mem[mcp]"
mm install-all              # auto-wires every detected AI CLI
mm install-model            # downloads mind-mem-4b GGUF + imports to Ollama
```

That's it for most users. Reload your CLI and `mind-mem` MCP tools are
live. The rest of this doc explains what these commands do, every flag
they support, and how to upgrade to the Postgres backend.

---

## Tier 1 — Quick (Markdown files + remote LLM)

**What you get**: full mind-mem stack. The blocks are Markdown files, and
SQLite holds the index beside them. Recall, hybrid
search, governance, MCP server. No local LLM.

```bash
pip install "mind-mem[mcp]"
mm install-all
```

Plain `pip install mind-mem` has no MCP server: that needs the `mcp` extra.

**Verify**:

```bash
mm status      # workspace + config sanity check
mm recall "anything"
```

**Workspace location** (where blocks + index live):

- `export MIND_MEM_WORKSPACE=/path/to/your/workspace` names it.
- Without it: the current folder. A folder that already holds memory is
  used only when `mind-mem-init` made it or `mm trust` took it.

---

## Tier 2 — Recommended (Markdown files + Ollama local LLM)

Everything in Tier 1 **plus** a 4 B-parameter LLM (`mind-mem-4b`)
running locally for extraction + governance.

**Prerequisite**: install Ollama from <https://ollama.com/download>.

```bash
pip install "mind-mem[mcp]"
mm install-all
mm install-model
```

That third command:

1. Downloads `mind-mem-4b-Q4_K_M.gguf` (~2.5 GB) from HuggingFace into
   `~/.cache/mind-mem/`.
2. Writes a Modelfile and runs `ollama create mind-mem:4b`.
3. Sets `OLLAMA_KEEP_ALIVE=-1` so the model stays in VRAM (~5 GB).
4. Smoke-tests the model.

**Hardware**: fits in 6 GB VRAM (consumer RTX 3060 and up). CPU-only
also works, just slower.

**Verify**:

```bash
ollama list | grep mind-mem
mm install-model --dry-run   # safe re-run shows the plan, makes no changes
```

---

## Tier 3 — Full (Postgres backend + everything)

Use this when you want:

- Concurrent reads from many CLIs without SQLite WAL contention.
- pgvector HNSW indexing for sub-100 ms vector search at scale.
- Replicated read/write routing.

### 3a. Install + start Postgres

Ubuntu / Debian:

```bash
sudo apt install -y postgresql-16 postgresql-16-pgvector
sudo systemctl enable --now postgresql
```

macOS (Homebrew):

```bash
brew install postgresql@16 pgvector
brew services start postgresql@16
```

### 3b. Create the `mindmem` role + database

```bash
sudo -u postgres psql <<'SQL'
CREATE USER mindmem WITH PASSWORD 'change-me-to-a-real-password';
CREATE DATABASE mindmem OWNER mindmem;
GRANT ALL PRIVILEGES ON DATABASE mindmem TO mindmem;
\c mindmem
CREATE EXTENSION IF NOT EXISTS vector;
SQL
```

### 3c. Allow password auth from localhost

Add to `/etc/postgresql/16/main/pg_hba.conf` (path varies on macOS):

```
local   mindmem   mindmem                          md5
host    mindmem   mindmem   127.0.0.1/32           md5
```

Then reload: `sudo systemctl reload postgresql`.

### 3d. Point mind-mem at Postgres

Edit your `mind-mem.json`:

```json
{
  "block_store": {
    "backend": "postgres",
    "dsn": "postgresql://mindmem:YOUR_PASSWORD@127.0.0.1:5432/mindmem",
    "schema": "mind_mem"
  },
  "recall": { "provider": "postgres", "vector_enabled": true, "rrf_k": 60, "model": "mxbai-embed-large" }
}
```

Put these keys into the `recall` section that is there; keep its other keys.

### 3e. Migrate the blocks of an existing Markdown workspace (if any)

```bash
export MIND_MEM_DSN="postgresql://mindmem:YOUR_PASSWORD@127.0.0.1:5432/mindmem"
mm migrate-store --from markdown --to postgres --dry-run   # prints the counts, writes nothing
mm migrate-store --from markdown --to postgres --execute
```

### 3f. The vector index

There is nothing to do. When the `vector` extension is there (§3b), the store
adds the `embedding` column and its HNSW index, `blocks_embedding`, itself.

### 3g. Verify

```bash
mm doctor   # "block_store_class" should be "PostgresBlockStore"
mm recall "test"
```

---

## Command reference — every flag

### `mm install-all`

Auto-detects every installed client of the registry on your machine and
writes the right config + system-prompt for each. The registry holds 69
clients: `mm detect` lists the ones on your machine, and
[Client Integrations](client-integrations.md) lists them all.

```bash
mm install-all [--agent NAME]... [--dry-run] [--force] [--no-mcp]
```

| Flag | Meaning |
|---|---|
| `--agent NAME` | Restrict to specific agents. Repeat for multiple. Default = auto-detect every installed client. |
| `--dry-run` | Show what would change, write nothing. |
| `--force` | Replace the mind-mem block or entry of an earlier install. Your own text and settings stay with and without it. |
| `--no-mcp` | Skip native MCP server registration. Default = write both the text hook AND the MCP entry for every MCP-aware client. |

**What it writes per client**:

- Text system-prompt: `AGENTS.md`, `.cursorrules`, `.windsurfrules`,
  `.clinerules`, `.roo/system-prompt.md` — each gets the canonical Memory
  Protocol snippet (recall, propose_update, hybrid_search, hallucination
  guardrail). Gemini gets one instruction in `.gemini/settings.json`, and
  Aider a `read:` line in `.aider.conf.yml`.
- MCP entry that starts the installed `mind-mem-mcp` program (from a source
  checkout: `python3 /…/mcp_server.py`) with `MIND_MEM_WORKSPACE` set. Goes into the right format for each client
  (Codex TOML, Gemini/Cursor/Windsurf JSON, etc.).

After a mind-mem version bump that improves the protocol text, add `--force`
to replace the earlier snippet; the rest of each file stays. A snippet that
you changed yourself stays as it is, and the command says so.

### `mm install-model`

Downloads `mind-mem-4b-Q4_K_M.gguf` from HuggingFace at a pinned revision,
compares its SHA-256 with the one that ships in the package, and imports it
into Ollama. Another file is refused and never imported. Idempotent — safe to
re-run.

```bash
mm install-model [--model NAME] [--name TAG] [--dest PATH] [--keep-alive VAL] [--dry-run]
```

| Flag | Default | Meaning |
|---|---|---|
| `--model` | `mind-mem-4b-Q4_K_M.gguf` | Which GGUF file on HF to fetch: one whose SHA-256 ships in this version. |
| `--name` | `mind-mem:4b` | Ollama tag to register the model under. |
| `--dest` | `~/.cache/mind-mem/mind-mem-4b-Q4_K_M.gguf` | Local download path. |
| `--keep-alive` | `-1` | Ollama keep-alive value. `-1` = forever, `30m` = 30 minutes, etc. |
| `--dry-run` | — | Print the plan, change nothing. |

**Other model formats** (advanced users):

- **Full bf16 safetensors** (8.4 GB) — for fine-tuning or
  high-performance serving via vLLM / exllamav2:

  ```bash
  huggingface-cli download star-ga/mind-mem-4b
  ```

- **Other quantizations** — only Q4_K_M is published. Build others
  yourself with `llama.cpp`'s `convert_hf_to_gguf.py` + `quantize`.

### `mm status`

Workspace + configuration sanity check. Use this first when something
seems wrong.

```bash
mm status
```

Returns JSON with `workspace`, `exists`, `config_exists` and one
`<folder>_dir_exists` for `decisions`, `tasks`, `entities`, `intelligence`
and `memory`. For the backend and the index, run `mm doctor`.

### `mm recall` / `mm context` / `mm inject`

Direct CLI for memory queries.

- `mm recall "$query"` — JSON results, scored.
- `mm context "$query"` — JSON: the blocks that fit `--max-tokens`, and
  the ones that were left out.
- `mm inject --agent claude-code "$query"` — writes the context block to
  stdout in the agent's expected snippet format.

### `mm serve` / `mm http-serve`

- `mm serve` — runs the REST API on port 8080. Requires
  `pip install "mind-mem[api]"`. (The MCP server that each client starts
  is `mind-mem-mcp`.)
- `mm http-serve --port 8765` — runs the small HTTP transport, which needs
  no extra package. Requires a token in the `X-MindMem-Token` header.

---

## Optional environment variables

| Var | Default | Use |
|---|---|---|
| `MIND_MEM_WORKSPACE` | the current folder | workspace dir |
| `MIND_MEM_TOKEN` | unset | bearer token for the server doors (`mm http-serve`, REST, MCP HTTP); `MIND_MEM_TOKENS` replaces it during a rotation |
| `MIND_MEM_ENCRYPTION_PASSPHRASE` | unset | selects the [encrypted store](configuration/storage-backend.md#encrypted-backend) for the Markdown files; it seals no existing plain file |
| `OLLAMA_KEEP_ALIVE` | `-1` after `mm install-model` | how long Ollama keeps `mind-mem:4b` in VRAM |
| `OLLAMA_HOST` | `http://localhost:11434` | use a remote Ollama box |
| `MIND_MEM_LLM_BASE_URL` | the vLLM address | address of an OpenAI-style endpoint; set `extraction.backend` in `mind-mem.json` to `openai-compatible` for it |

---

## Multi-CLI setup notes

After `mm install-all`, **all detected CLIs share one
workspace by default** so a fact captured in one tool is immediately
visible to every other.

| CLI | Wiring path |
|---|---|
| Claude Code | hooks in `~/.claude/settings.json` (`SessionStart` → `mm status` and `mm resume-on-start`, `Stop` → `mm status`) + JSON `mcpServers.mind-mem` in `~/.claude.json` |
| Codex | TOML `[mcp_servers.mind-mem]` |
| OpenCode (1.x / 2.x) | JSON `mcp.mind-mem` in `~/.config/opencode/opencode.json` + Memory Protocol in `~/.config/opencode/AGENTS.md` |
| Gemini | JSON `mcpServers.mind-mem` in `~/.gemini/settings.json` |
| Cursor | JSON `mcpServers.mind-mem` in `~/.cursor/mcp.json` |
| Windsurf | JSON `mcpServers.mind-mem` in `~/.codeium/windsurf/mcp_config.json` |
| Roo | JSON `mcpServers.mind-mem` |
| Continue | YAML `mcpServers` entry in `~/.continue/config.yaml`, when that file exists |
| Vibe (Mistral) | TOML inline-table in `~/.vibe/config.toml` `mcp_servers` array |
| OpenClaw | hooks `hooks.internal.entries.mind-mem` and MCP `mcp.servers.mind-mem` in `~/.openclaw/openclaw.json` |
| Copilot | instructions file `<workspace>/.github/copilot-instructions.md`; the `copilot-cli` and `vscode` entries write MCP |

To override the workspace per-CLI, edit the `MIND_MEM_WORKSPACE` env
in that CLI's config block.

---

## Troubleshooting

### `mm install-all` skipped a CLI I have installed

`mm install-all` checks for the binary on PATH **and** the standard
config dir (`~/.codex`, `~/.gemini`, etc.). If your CLI is installed
under a non-standard path, force it:

```bash
mm install-all --agent codex
```

### `mm install-model` says `ollama not found on PATH`

Install Ollama from <https://ollama.com/download>, then re-run.

### `mm install-model` succeeded but `ollama run mind-mem:4b` is slow on first call

Expected. The model loads into VRAM on first inference (~10 s).
After that it stays loaded indefinitely (`OLLAMA_KEEP_ALIVE=-1`).
Subsequent calls are < 100 ms first-token.

### Postgres recall returns 0 results but `mm doctor` shows blocks present

A missing index is not the cause: it makes a search slower, not empty.

- `mm migrate-store` stores no file name with a block. While `mind-mem.json`
  has `recall.namespace_properties` (`mind-mem-init` writes it), recall leaves
  out each block with no file name. If you did not change that section, empty it
  with these commands: its first values restrict nothing.

  ```bash
  mm bind --rebind   # accepts your hand edit of §3d: look at mind-mem.json first
  mm config set recall.namespace_properties '{}'
  ```

  Do not empty it by hand. After a hand edit `mm config set` refuses, and with
  `governance_mode` `propose` or `enforce` governed writes are blocked too, until
  `mm bind --rebind`.

- With `"sqlite"` as `recall.backend` in `mind-mem.json` (`mind-mem-init` writes
  that for a Postgres workspace), recall reads a local index of the blocks. Run
  `mm doctor --rebuild-cache` to fill it from Postgres.
- Search for a word that stands in a block. Without vectors, a search finds a
  block only by its words. `mm migrate-store` makes vectors for the blocks that
  it brings over only with `--with-embeddings`.

### Recall logs show `propagate_scores_failed: no such column: intent_type`

You upgraded mind-mem across a schema migration. The SQLite retrieval-log
auto-migrate covers fresh databases, but ones created before 2026-04 can miss
it. Check, then add the missing columns (`intent_type`, `stage_counts`):

```bash
mm doctor                       # reports the drift; changes no data, only closes files that other accounts can open
mm doctor --migrate-recall-log  # adds the missing columns; no-op on fresh DBs
```

### MCP server not visible in CLI after `mm install-all`

Restart the CLI. Most clients only re-read MCP config at startup.

---

## Versions

- mind-mem source version: 5.0.8. Published package versions are listed on [PyPI](https://pypi.org/project/mind-mem/#history).
- mind-mem-4b model: v4.1.1 weights (full fine-tune of Qwen3.5-4B), **reported 133/133** — 111 main probes plus 22 held-out paraphrases, two using inference-time anchors. This is the published evaluation, not a new independent run; see the [model card on Hugging Face](https://huggingface.co/star-ga/mind-mem-4b) for the breakdown and known limitations.
- Postgres: 16+ recommended, 14+ supported
- Postgres pgvector: 0.6.0+
- Ollama: 0.3.0+
- Python: 3.11+

---

## Next steps

- **Add memory to your daily flow**: see `docs/getting-started.md`
- **Use mind-mem-4b for extraction**: `docs/mind-mem-4b-setup.md`
- **Run the MCP server over HTTP** (multi-host setup): `docs/rest-api.md`
- **Operate the governance pipeline**: `docs/governance.md`

If anything in this guide is wrong on your system, please open an
issue at <https://github.com/star-ga/mind-mem/issues> with the output
of `mm status` + the failing command.
