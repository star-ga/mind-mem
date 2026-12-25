# Setup

Installation and configuration guide for mind-mem. The core uses Python's
standard library. Optional backends and model integrations add dependencies;
the C kernel backend has a Python fallback.

## 1. Install

```bash
# Basic install — CPU-only, pure stdlib core
pip install mind-mem

# With MCP server support
pip install mind-mem[mcp]

# With optional local embeddings (ONNX)
pip install mind-mem[embeddings]

# With cross-encoder reranking
pip install mind-mem[cross-encoder]

# Combined extra (see pyproject.toml for separately shipped extras)
pip install mind-mem[all]
```

The core supports Python 3.11–3.14 without required native dependencies.
Optional integrations have their own Python, platform and service requirements.

### Locked optional ML stack

From a source checkout, the embedding and reranking stack has a complete
transitive lock with SHA-256 hashes:

```bash
pip install --require-hashes -r requirements-optional.txt
```

The direct pins are maintained in `requirements-optional.in`, together with the
resolution cutoff (`# exclude-newer: <RFC 3339 timestamp>`) that makes the lock
reproducible. To regenerate, use that cutoff (bump it first to pick up newer
transitive releases):

```bash
uv pip compile requirements-optional.in --universal --generate-hashes \
  --python-version 3.11 --exclude-newer "<cutoff>" \
  --output-file requirements-optional.txt
```

The resolver emits Python and platform markers. Wheel availability still limits
installation. Metadata resolution was checked for CPython 3.11–3.14 on x86_64
Linux (manylinux 2.28) and Windows. The ONNX Runtime 1.32.0 pin has
no CPython 3.10 wheel. Windows ARM is unresolved for the pinned Torch dependency.
The generic macOS ARM probe targets macOS 13, while the published ONNX wheel
requires macOS 14; that profile has not been validated.

CI resolves the complete lock without installing the ML stack and audits the
active package versions against advisories. This checks dependency metadata;
it does not execute the models or verify downloaded wheel bytes. Installation
with `--require-hashes` performs the artifact hash checks. The lock can include
large Torch/CUDA packages and does not include trained model weights.

## 2. Initialise a workspace

```bash
# Create a new workspace in ./demo
mind-mem-init ./demo

# Or use an existing directory
cd my-project
mind-mem-init .
```

That command creates the standard directory layout:

```
workspace/
├── mind-mem.json         # config (see §3)
├── decisions/            # decision blocks
├── tasks/                # task blocks
├── entities/             # entity blocks
├── intelligence/         # signal capture
├── memory/               # daily logs + WAL + cores
└── .sqlite_index/        # FTS5 + block_meta index (auto-built)
```

## 3. Configuration (`mind-mem.json`)

Minimal config:

```json
{
  "version": "4.4.0",
  "workspace_path": ".",
  "auto_capture": true,
  "auto_recall": true,
  "governance_mode": "detect_only"
}
```

### Full config with every knob

```json
{
  "version": "4.4.0",
  "workspace_path": ".",
  "governance_mode": "detect_only",
  "recall": {
    "backend": "hybrid",
    "rrf_k": 60,
    "bm25_weight": 1.0,
    "vector_weight": 1.0,
    "query_expansion": { "enabled": false },
    "dedup": { "enabled": false }
  },
  "cognitive_forget": {
    "importance_threshold": 0.25,
    "stale_days": 14,
    "archive_after_days": 60,
    "grace_days": 30
  },
  "context_core": {
    "cores_dir": "memory/cores"
  },
  "vault": {
    "path": "/path/to/obsidian/vault",
    "sync_dirs": ["decisions", "entities", "projects", "daily"],
    "exclude": [".obsidian", ".trash", "templates"],
    "reverse_sync": true,
    "conflict_policy": "vault_wins",
    "sync_interval_minutes": 5
  },
  "memory_mesh": {
    "enabled": false,
    "peers": []
  },
  "extraction": {
    "enabled": true,
    "model": "mind-mem:4b",
    "backend": "ollama"
  }
}
```

### LLM backend selection (v3.1.0)

`extraction.backend` accepts `ollama` (default), `vllm`,
`openai-compatible`, `llama-cpp`, `transformers`, or `auto`. The
`auto` mode probes each in order until one responds.

For vLLM or any OpenAI-compatible endpoint, set environment overrides:

```bash
# vLLM (default is http://127.0.0.1:8000/v1)
export MIND_MEM_VLLM_URL="http://gpu-host:8000/v1"

# Any OpenAI-compatible endpoint (LM Studio, llama-server, TGI, OpenAI)
export MIND_MEM_LLM_BASE_URL="http://lmstudio:1234/v1"
export MIND_MEM_LLM_API_KEY="optional-key"
```

See [Configuration Reference](configuration.md#extraction-llm-backend) for full details.

## 4. MCP server (for Claude Code / OpenClaw / any MCP-compatible agent)

```jsonc
// ~/.claude/mcp.json
{
  "mcpServers": {
    "mind-mem": {
      "command": "python3",
      "args": ["-m", "mind_mem.mcp_entry"],
      "env": {
        "MIND_MEM_WORKSPACE": "/absolute/path/to/workspace"
      }
    }
  }
}
```

Restart Claude Code. All 107 MCP tools (recall, recall_with_axis,
verify_merkle, observe_signal, graph_query, build_core,
agent_inject, etc.) become available.

## 5. All clients at once (v3.1.0 recommended)

Since v3.1.0, the fastest path for any setup is:

```bash
mm detect        # list every client mind-mem recognises on this machine
mm install-all   # write hook + native MCP config for every detected client
```

This installs **both** the text-hook (visibility + auto-capture) **and**
the native MCP server entry (full 107-tool surface) for all 41 MCP-aware clients
(Claude Code, Codex, Gemini, Cursor, Windsurf, VS Code, Zed, Qwen Code, Kimi
Code, Amp, Goose, Kiro, Junie, Cline, Roo, Continue, OpenClaw and more; see
`docs/client-integrations.md`). Clients that keep MCP in their UI get printed
manual steps; clients without MCP support (Aider, NanoClaw, NemoClaw, Cody,
Qodo) get the hook only.

Pass `--no-mcp` to skip native MCP registration:

```bash
mm install-all --no-mcp   # hook config only
```

## 5a. Single-client install

Use `mm install` for a single client, or the legacy `mm hook install`:

```bash
mm install codex                              # hook + MCP
mm install gemini                             # hook + MCP
mm hook install --agent aider --workspace .   # hook only (legacy path)
```

`mm install` writes the right config file (AGENTS.md, .cursorrules,
.windsurfrules, .aider.conf.yml, GEMINI.md, …) for whichever agent
you target. See [Client Integrations](client-integrations.md) for
per-client MCP config paths and formats.

## 6. Optional: MIND native kernels

MIND-Mem ships four **hot-path Python kernels** (BM25F scoring,
SHA3-512 chain verify, vector similarity, RRF fusion) with a loader
that swaps in the STARGA proprietary MIND-compiled native library
when present. The native library is **not bundled** with this public
repo. To opt in:

```bash
# The path must resolve inside one of the package's lib/ directories
# (<package>/lib, <parent-of-package>/lib, <repo>/lib). A path outside
# them is refused and logged as `ffi_env_lib_rejected` — the loader will
# not pull an arbitrary shared object into the process.
export MIND_MEM_KERNELS_SO=/path/to/mind-mem/lib/libmindmem.so
```

`MIND_MEM_LIB` is the same knob under the older name and is probed
first. When neither is set, points outside the allowlist, or names a
missing file, MIND-Mem transparently falls back to the pure-Python
kernels in `mind_mem.mind_kernels`. There is **no behaviour change**
other than throughput — everything works without the native library.

Both variables, and an explicit `mind_ffi.load_kernels(path=...)`, go
through the single loader `mind_mem.mind_ffi.load_kernels()`.

## 7. Optional: ledger anchoring

Set a chain endpoint + signer if you want Merkle roots published to
an external ledger:

```json
{
  "ledger_anchor": {
    "enabled": true,
    "chain": "sepolia",
    "endpoint_url": "https://rpc.sepolia.org",
    "anchor_every_n_blocks": 100
  }
}
```

When the poster clears a transaction, call
`mind_mem.ledger_anchor.anchor_root(history, root, tx_hash=...)`
so the local audit log records the confirmation. Without an
external poster, local records stay in `status="pending"` — still
fully auditable, just not on-chain.

## 8. Environment variables

| Var | Default | Purpose |
|---|---|---|
| `MIND_MEM_WORKSPACE` | `$(pwd)` | Active workspace path |
| `MIND_MEM_KERNELS_SO` | unset | Path to MIND native library (opt-in, allowlisted to `lib/`) |
| `MIND_MEM_LIB` | unset | Same, probed first (allowlisted to `lib/`) |
| `MIND_MEM_ADMIN_TOKEN` | unset | Required for admin-scoped MCP tools |
| `MIND_MEM_SCOPE` | `user` | Override MCP scope when stdio |
| `PYPI_API_TOKEN` | unset | Only for maintainers (local publish) |

## 9. Verifying an install

```bash
mind-mem-verify ./demo --json
# → prints JSON with exit_code=0 on a clean workspace
```

The verifier opens ledgers read-only (`mode=ro`) so running it on a
production workspace is safe.

## 10. Upgrading

### To 5.0.6

Coming from 5.0.4 or older, read [To 5.0.5](#to-505) first.

- **A PostgreSQL store that several programs share:** update all of them. One program of 5.0.5 or older that
  starts while a read transaction is open stops the searches of every other program until that read ends.
- **Workspace in the current folder:** a command without `MIND_MEM_WORKSPACE` serves the current folder only
  when you took it as yours. Run `mm trust` once in a folder that is there already, or set `MIND_MEM_WORKSPACE`
  to its absolute path.
- **`mm http-serve` with one token:** the admin routes need `MIND_MEM_ADMIN_TOKEN`. Set it, or set
  `MIND_MEM_HTTP_SINGLE_TIER=1` to give the one token full access.
- **`mm ingest-serve`:** when a credential is configured, producers send it as `X-MindMem-Token` or as a bearer.
- **Two-party approval with API keys:** issue the keys of approvers with `python3 -m mind_mem.api.issue_key`.
- **Web console:** it asks for `MIND_MEM_CONSOLE_TOKEN` on every bind.
- **An index built by another embedding model** is reported as `index_model_mismatch`, and the vector part of a
  search rests until the index is built again: `python3 -m mind_mem.recall_vector --index`. For a PostgreSQL
  store set `recall.model` to the model that made its vectors.

### To 5.0.5

Stop all programs of 5.0.4 and older that use a workspace before the first start with 5.0.5:
when a 5.0.5 program is killed while it holds a lock, an older program cannot write there, or cannot
start, for up to 300 seconds, and a passphrase rotation beside an older program that writes can leave a
sealed file that does not open.

### From 1.9.x

v2.0.0 was the first stable 2.x; no breaking config changes. Run:

```bash
pip install --upgrade mind-mem
```

Re-run `mind-mem-init` with no arguments to add any new directories
from the 2.x layout (it's idempotent — existing data is untouched).
