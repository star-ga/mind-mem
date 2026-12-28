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
  "version": "5.0.7",
  "auto_capture": true,
  "auto_recall": true,
  "governance_mode": "detect_only"
}
```

### Example config

```json
{
  "version": "5.0.7",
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
  "memory_mesh": {
    "enabled": false,
    "peers": []
  },
  "extraction": {
    "enabled": false,
    "model": "qwen3.5:9b",
    "backend": "auto"
  }
}
```

`mm vault scan <vault_root>` prints parsed notes. `mm vault write` writes one note. A `vault` object in `mind-mem.json` is not read.

### LLM backend selection (v3.1.0)

`extraction.backend` missing-key default is `auto`. It tries `ollama`, then
each local model server that answers (`vllm` and `openai-compatible` among
them), then `llama-cpp`, then `transformers`. `extraction.model` missing-key default is `qwen3.5:9b`.
`mind-mem:4b` with `backend` `ollama` is the recommended local tag, and
`extraction.enabled` stays `false` until you turn it on.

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

### To 5.0.8

Coming from 5.0.6 or older, read [To 5.0.7](#to-507) first. The changelog names each step with its reason.

- **Update every program of a workspace together**, as with each release.
- **`mm http-serve` with a token:** a token reads the blocks of `shared` now. Set `MIND_MEM_HTTP_WHOLE_CORPUS=1` when your
  clients need the whole workspace.
- **A PostgreSQL store whose tables belong to another user:** let the owner of the tables start 5.0.8 once. It adds one column
  to the deletion journal. Until then every write works, and a delete is noted there without its approval.
- **A workspace with sealed files:** a search finds their memories now, and needs the passphrase for it. Without the
  passphrase it refuses and gives no empty answer, and a write is refused too.
- **`v4.redaction` is on:** every door that stores text asks the policy now, the capture programs too. A section that is
  no object, and a `mind-mem.json` that does not parse, are a malformed policy: a storing call is refused until the file is
  right.
- **A model server or a federation peer at a private address behind a proxy:** it is asked directly now, also by the Go
  client.
- **The `arch_*` tools over HTTP:** list the folders in `MIND_MEM_ARCH_ALLOWLIST`.
- **Graph edges that cite a web address or a standard:** they are kept and not shown. Cite a block that holds the reference.
- **A Pinecone index with memories that you deleted before this version:** empty the namespace once and build the index again.

### To 5.0.7

Coming from 5.0.5 or older, read [To 5.0.6](#to-506) first. The changelog names each step with its reason.

- **Do not rewind a snapshot or restore one with 5.0.6 or older.** On a PostgreSQL store the rewind of a snapshot that
  never finished removed every row. Update first.
- **Update every program of a workspace together.** 5.0.6 cannot open a sealed file that 5.0.7 wrote.
- **Run `mm doctor` once in each workspace.** It closes files that other accounts of the machine can open, and lists API
  keys that no server accepts any more.
- **Rebuild the search index once:** `python3 -m mind_mem.sqlite_index build -w <workspace> --full`. An earlier version
  could miss a block that landed while its file was being indexed.
- **Run `mm install-all` once** when you use the openclaw hook: an update of the package does not change its copy.
- **After `mm token rotate`:** clients of REST and MCP HTTP send the new token. While `MIND_MEM_TOKENS` is set,
  `MIND_MEM_TOKEN` opens nothing.
- **`mm http-serve` with a token:** set `MIND_MEM_HTTP_WHOLE_CORPUS=0` to give a token the blocks of `shared` only. That is
  the default from 5.0.8 on.
- **A proxy on the same machine in front of REST or MCP HTTP:** set `FORWARDED_ALLOW_IPS` to its address.
- **An endpoint that answers with a redirect** is refused: set its final URL.
- **A corpus file that you edit by hand:** `mind-mem-verify` reports it (exit code 12). `mm anchor --accept-changed` takes
  the text that is there.
- **A sealed file that you change, link, rename or remove by hand:** run `mm seal accept` after it.
- **`audit_pinned_models`:** `verify` needs `pubkey`, the public key file of the signer.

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
