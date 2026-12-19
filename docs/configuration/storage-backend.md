[Back to the configuration reference](../configuration.md)

## Block Store (Storage Backend)

Controls which storage backend is used for Markdown block I/O. Added in v3.2.0.

```json
{
  "block_store": {
    "backend": "markdown"
  }
}
```

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `block_store.backend` | string | `"markdown"` | Storage backend for block data. See Backend Values below. |
| `block_store.dsn` | string | (none) | Connection string for the Postgres backend. Example: `"postgresql://user:pass@localhost/mind_mem"`. |
| `block_store.schema` | string | `"mind_mem"` | Database schema name for the Postgres backend. |

### Backend Values

| Value | Description | Requirements |
| --- | --- | --- |
| `"markdown"` | Default. Reads and writes plain Markdown files under the workspace corpus directories. Zero dependencies. | None |
| `"encrypted"` | Transparent authenticated encryption at rest (HMAC-SHA256 keystream + encrypt-then-MAC; **not** AES/SQLCipher — the recall index is not encrypted) via `EncryptedBlockStore`. Wraps the markdown backend. | `MIND_MEM_ENCRYPTION_PASSPHRASE` env var must be set to a non-empty string. |
| `"postgres"` | Postgres-backed block store with atomic snapshot/restore, upsert writes, FTS search, and read-replica routing. Ships in v3.2.0. | `block_store.dsn` required; `pip install "mind-mem[postgres]"`. |

### Encrypted Backend

Set the passphrase via environment variable (never in the config file):

```bash
export MIND_MEM_ENCRYPTION_PASSPHRASE="your-strong-passphrase"
```

Then set the backend in `mind-mem.json`:

```json
{
  "block_store": {
    "backend": "encrypted"
  }
}
```

The factory raises `ValueError` immediately if `backend` is `"encrypted"` and the environment variable is absent or empty, preventing silent plaintext fallback.

### Postgres Backend (v3.2.0+)

```json
{
  "block_store": {
    "backend": "postgres",
    "dsn": "postgresql://mind_mem:secret@localhost:5432/mind_mem_db",
    "schema": "mind_mem"
  }
}
```

Install the optional dependency before enabling:

```bash
pip install "mind-mem[postgres]"
```

See `docs/storage-backends.md` for Docker Compose setup, schema details, read-replica routing, and performance tuning.

### Factory API

```python
from mind_mem.storage import get_block_store

# Auto-load backend from <workspace>/mind-mem.json
store = get_block_store("/path/to/workspace")

# Or pass config explicitly (useful in tests)
store = get_block_store("/path/to/workspace", config={"block_store": {"backend": "markdown"}})
```

---

## Environment Variables

Environment variables take precedence over config file values where applicable.

| Variable | Description |
| --- | --- |
| `MIND_MEM_WORKSPACE` | Workspace path. Used by the MCP server, hooks, and scripts to locate the workspace. This is the ONLY way to set it in config-space — `workspace_path` was removed in 5.0.2 because nothing read it. Falls back to `"."` (current directory). |
| `MIND_MEM_TOKEN` | Bearer token for HTTP MCP transport authentication. When set, protected HTTP requests must authenticate. Not required for stdio transport. Can also be passed via `--token` CLI flag. HTTP/REST authentication fails closed without configured credentials or an explicit loopback opt-in validated by the official launcher. Other configured credential mechanisms retain their own verification requirements; the opt-in never bypasses them. |
| `MIND_MEM_ADMIN_TOKEN` | Separate admin bearer token for privileged REST endpoints. Same fail-closed contract as `MIND_MEM_TOKEN`. |
| `MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST` | Development opt-in (set to `1` / `true` / `yes`), also available as `--allow-unauthenticated-localhost` on `mind-mem-mcp serve` and `mind-mem-rest`. The official launcher must validate a loopback bind (`127.0.0.1` / `::1` / `localhost`), and no authentication mechanism may be configured. REST apps constructed directly with `create_app()` fail closed even when this variable is set; the environment variable and request Host header cannot establish the server's bind address. Never enable anonymous access in production. Under a configured or invalid namespace ACL, anonymous MCP HTTP refuses every tool call and resource read. |
| `MIND_MEM_LOG_LEVEL` | Logging level for structured JSON logging. Valid values: `DEBUG`, `INFO`, `WARNING`, `ERROR`. Default: `INFO`. |
| `MIND_MEM_LIB` | Absolute path to the compiled MIND kernel shared library (`libmindmem.so` / `libmindmem.dylib`). Overrides the default search paths. Must point to a file within the `lib/` directory of the MIND-Mem installation for security. |
| `MIND_MEM_HOME` | Path to the MIND-Mem installation directory. Used by the OpenClaw hook (`handler.js`) to locate scripts when they are not co-located with the workspace. |
| `MIND_MEM_VLLM_URL` | Base URL for a local vLLM OpenAI-compatible server. Default: `http://127.0.0.1:8000/v1`. Used only when `extraction.backend` is `"vllm"` or `"auto"`. |
| `MIND_MEM_LLM_BASE_URL` | Base URL for any OpenAI-compatible endpoint (LM Studio, llama-server, TGI, OpenAI, etc.). No default. Used only when `extraction.backend` is `"openai-compatible"` or `"auto"`. |
| `MIND_MEM_LLM_API_KEY` | Optional API key for the `openai-compatible` backend. Sent as `Authorization: Bearer <key>`. Not required for local endpoints. |
| `MIND_MEM_ENCRYPTION_PASSPHRASE` | Passphrase for the `encrypted` block store backend. Required when `block_store.backend` is `"encrypted"`. Never put this value in the config file — always use an environment variable or a secret manager. |

---

## MIND Kernel Configuration

In addition to `mind-mem.json`, MIND-Mem supports `.mind` kernel files -- INI-style configuration files in the `mind/` directory of the workspace. These provide fine-grained tuning for the recall pipeline.

Kernel files are loaded by `mind_ffi.py` and override BM25 parameters and field weights at query time.

### Kernel File Format

```ini
[bm25]
k1 = 1.5
b = 0.8

[fields]
Statement = 3.0
Tags = 2.0
Title = 2.5
```

### Available Kernels

Kernel files are discovered from `<workspace>/mind/` and listed via the `list_mind_kernels` MCP tool. Common kernel names include:

| Kernel | Purpose |
| --- | --- |
| `recall.mind` | BM25 parameters (`k1`, `b`) and field weight overrides |
| `rm3.mind` | RM3 expansion parameters |
| `rerank.mind` | Reranking configuration |
| `temporal.mind` | Temporal scoring adjustments |
| `adversarial.mind` | Adversarial query handling |
| `hybrid.mind` | Hybrid search tuning |

Kernel parameters override in-code defaults when present. The `get_mind_kernel` MCP tool reads a specific kernel as structured JSON.

---

