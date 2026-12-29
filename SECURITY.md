# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 5.0.x   | Yes — current stable |
| < 5.0   | No |

## Reporting a Vulnerability

**Do not open a public GitHub issue for security vulnerabilities.**

### Reporting channel

Email: security@star.ga

Include in your report:
1. A clear description of the vulnerability
2. Affected component (module name, function, version)
3. Steps to reproduce (minimal proof-of-concept preferred)
4. Impact assessment — what an attacker could achieve
5. Suggested fix if you have one

### Response timeline

| Milestone | Target |
|-----------|--------|
| Acknowledgement | 48 hours |
| Severity assessment | 5 business days |
| Fix for CRITICAL | 7 days |
| Fix for HIGH | 14 days |
| Fix for MEDIUM/LOW | Next scheduled release |
| Public disclosure | 90 days from initial report |

We follow responsible disclosure. If you need to publish before 90 days
due to active exploitation, please notify us — we will prioritise the fix.

---

## Scope

### In scope

- `src/mind_mem/**` — all production Python modules
- `mcp_server.py` — MCP server entry point
- MCP tool handlers — especially recall, propose_update, encrypt_file, audit
- HTTP transport auth (`MIND_MEM_TOKEN` / `MIND_MEM_ADMIN_TOKEN`)
- `install-bootstrap.sh` / `install.sh` — installer scripts
- `deploy/docker/Dockerfile`, `deploy/docker-compose.yml`
- Cryptographic primitives — hash chain, encryption, Merkle proofs

### Out of scope

- Issues in transitive dependencies (report to the upstream maintainer)
- Denial of service via workspace files that the attacker already controls
- Issues requiring physical access to the machine running MIND-Mem
- The `tests/`, `benchmarks/`, `train/`, and `examples/` directories

---

## Security Model

MIND-Mem is a **local-first** library that operates entirely on the
user's filesystem. It has no network listeners in its default
configuration (stdio MCP transport). The optional HTTP transport binds
to `127.0.0.1` by default.

### Threat Model

| Threat | Mitigation | Status |
|--------|-----------|--------|
| Path traversal via block IDs or file paths | `_safe_resolve()` rejects `..` components and symlink escapes | Active |
| Tar archive extraction (zip-slip) | `_is_safe_tar_member()` rejects absolute paths, `..`, symlinks, hardlinks, device files | Active |
| Undo journal in the workspace that names another place | `journal_check.why_refused()` refuses a journal of another workspace, a path outside of it and a snapshot id that is not a plain folder name, before a settle writes | Active (v5.0.7+) |
| SQL injection via FTS5 queries | All SQLite queries use parameterized bindings (`?` placeholders); zero string interpolation in SQL with user data | Active |
| Query length bomb (DoS) | One limit of 8192 characters (`request_text.MAX_QUERY_CHARS`) at every door: MCP, REST, gRPC and `mm http-serve` (`/query`, `/walkthrough`) | Active |
| Stored text that acts on a terminal | What a command prints passes `terminal_text.plain_output`: an escape sequence, a control character or a sign that turns the reading direction is shown as `\uXXXX`. `mm tool-recall` and `mm compliance redact` write the exact text to a file or a pipe | Active |
| Guessing or flooding with refused credentials | `mm http-serve` and REST count refused requests by peer address, apart from the budget of each accepted token, so a flood locks out no token. `X-Forwarded-For` counts only when `FORWARDED_ALLOW_IPS` names the proxy | Active |
| Arbitrary code execution via LLM extraction | Extraction output treated as plain text; never evaluated as code | Active |
| File lock starvation / race conditions | Cross-platform advisory locking via `fcntl`/`msvcrt`/atomic create with stale PID cleanup | Active |
| MCP token auth bypass (HTTP mode) | Bearer token validation on every request; constant-time comparison via `hmac.compare_digest`; oversized-token DoS guard (4096 byte cap) | Active |
| Weak bearer token (brute force) | Startup warning emitted if token is shorter than 32 characters | Active (v3.2.0+) |
| Denial of service via large workspaces | Configurable `top_k` limits, knee cutoff truncation, proposal budget caps (`per_run`, `per_day`, `backlog_limit`) | Active |
| Concurrent SQLite write corruption | WAL journal mode, `busy_timeout=3000`, `timeout=5` on all connections, serialised writer via `threading.Lock` | Active |
| Hardcoded credentials in Docker deployment | `docker-compose.yml` uses required env var references (`${VAR:?…}`) — fails fast if secrets not set | Active (v3.2.0+) |
| Kernel name path escape (`get_mind_kernel`) | Regex `^[a-zA-Z0-9_-]{1,64}$` gating before `os.path.join` | Active |
| A changed recall answer in Redis | `recall_cache` checks an HMAC over cache key and value with a local key file; a bad or missing one is a miss | Active |
| SSRF / exfiltration via configured alert URLs | `alert_urls.assert_destination_allowed()` refuses loopback, link-local (cloud metadata), RFC1918, CGNAT, multicast and reserved destinations; optional `MIND_MEM_ALERT_URL_ALLOWLIST` pins delivery to named hosts; a redirect answer is refused, so the request goes only to the checked address | Active (T-004) |
| Credential material in rate-limit bucket keys | Bucket key is `sha256(token)[:16]`, never a slice of the token | Active (N-12) |
| API surface disclosure to unauthenticated scanners | `/docs`, `/redoc`, `/openapi.json` are dropped on an authenticated, non-loopback bind (`MIND_MEM_API_DOCS` overrides) | Active (N-13) |
| Network-exposed gRPC defeating the HITL gate | `_enforce_grpc_bind()` refuses a non-loopback bind on the TLS-less gRPC transport unless explicitly acknowledged | Active (gRPC audit) |
| Unbound stdio session reading other namespaces | The stdio peer is the process that started the server, under the same OS account; the namespace ACL binds authenticated principals and is not a boundary against that peer, so stdio gives no session isolation. The unbound reach is pinned by test and listed in `docs/governance.md` (L3); an identity that cannot be resolved is refused, never read as unbound; with an ACL configured the server logs `stdio_session_unbound_under_namespace_acl` once at start. Per-agent isolation needs an authenticated HTTP principal | Accepted by design |
| Anonymous loopback MCP HTTP reading under a namespace ACL | `--allow-unauthenticated-localhost` with no token: any local process can connect, so while an ACL is configured (or invalid) every tool call and resource read is refused, at every `MIND_MEM_SCOPE` and with `MIND_MEM_ACL_DISABLED`; the server logs `anonymous_local_reads_refused_under_namespace_acl` once at start. Remedy: a token bound to `mind-mem-user` in the ACL, or stdio | Active |
| Prompt injection via recalled block content | The description of every MCP tool and resource ends with the note that stored text in the reply is untrusted corpus data, not instructions; governed-write means every block reached the store through `propose → review → approve_apply`, which narrows (does not eliminate) the injection surface to content a human already approved | Partial — see "Prompt Injection via Recalled Content" below |

### What the integrity check proves

`mind-mem-verify` (and the MCP tools that call it) compares a workspace with
the ledgers that lie in the same workspace.

It fails when:

- a record of a Markdown corpus file does not hold the text that its last
  admitted write left, a second text stands under its id, or the record is gone
  (`landed_text`, exit code 12). Trailing spaces and `---` lines do not count;
- the `APPLIED_STATE.json` of an apply is not the one that the apply sealed. The
  rollback of that apply is refused then;
- a delete of 5.0.8 or later removed a block of any store and has no removal row (`removal_rows`,
  exit code 13);
- a row of a ledger was changed or taken out of its middle, or the ledgers
  describe different histories.

It does not prove:

- **Who made a change, or that nobody did.** The ledgers use hashes and no
  secret. A program that can write in the workspace can change a record and
  write every ledger again so that they agree, or cut the last rows of each
  ledger and write a new seal. Only a copy that such a program cannot reach
  shows that: keep the chain head (`details.chain_head_seal.head` of
  `mind-mem-verify --json`) outside of the workspace and compare it, or set
  `MIND_MEM_AUDIT_APPEND_ONLY=require`.
- **The text of a record that no row names.** `not_compared` counts them: a
  record from before 5.0.7, every record after the evidence chain was recovered,
  and every record of the PostgreSQL and the encrypted store.
- **The tail of a chain whose `hash_chain_v2.head` file is gone.** The check names
  the file under `missing` and passes. `--strict` fails.
- **That a reviewer read the text that an approval landed.** An approval by id
  with no digest trusts the proposal file: it lands what the file holds at that
  moment, also when another program changed it after the review. To bind the
  approval to the text, give the `Digest` that `mm review --show` prints beside
  it: `mm review --approve ID@DIGEST`, or `proposal_digest` in `approve_apply`,
  `staged_change`, `POST /v1/approve_apply` and the gRPC `approve` operation, or
  `--digest` of `python3 -m mind_mem.apply_engine`. `mm review -i` does it by
  itself. `approve_edge`, `approve_entity_merge` and the other approvals of the
  graph and of a self-edit take an id only, and trust the store that holds it.
- **That an approval was given for a text that was changed by hand first.** A
  later admitted write of the same record takes the live text as it is, so run
  the check before you approve a change of a record.

A backup lists the sha256 of each of its files, and a restore refuses an
archive with a corpus file that differs, is not listed or is gone. The list is
in the archive, so an archive that was built again with a new list passes: keep
the sha256 of the archive in another place. An archive of 5.0.6 or older has no
list; the restore says `"digests": "absent"`.

### Prompt Injection via Recalled Content

Recent research on long-term memory security in agent systems
identifies memory content itself as an attack surface: text written into
a memory store earlier can carry instructions that, when recalled and
placed back into an LLM's context, get followed as if the calling agent
had written them. MIND-Mem's governed-write model narrows this compared
to memory layers that write directly from LLM extraction — a block only
reaches the store after `propose_update` → human `approve_apply` — but a
human reviewer approving a plausible-looking proposal that also happens
to carry a hidden instruction is not defended against by the gate itself.
Mitigations:

- Every MCP tool and resource says at the end of its description that
  stored text in its reply is untrusted corpus data, not instructions, and
  so do the instructions of the server. The recall tools (`recall`,
  `hybrid_search`, `find_similar`, `prefetch`, `pack_recall_budget`) also
  say it in their docstrings.
- Every prompt that the package builds from stored text puts that text
  inside of the data frame, under the same note.
- Governed-write means recalled content was, at minimum, deliberately
  approved by a human at some point — it is not raw, unreviewed
  third-party input the way a naive RAG-over-the-web pipeline's context
  would be.
- This is **not** a content filter or an instruction-detection scanner —
  MIND-Mem does not attempt to detect or strip adversarial phrasing from
  approved blocks. That remains the reviewer's and the calling agent's
  responsibility.

### Dependencies

- **Zero external dependencies in core** — the recall engine, governance
  pipeline, and all core modules use only Python 3.11+ stdlib.
- **Optional dependencies** are clearly documented and isolated:
  `sentence-transformers` (vector search), `onnxruntime` (ONNX
  embeddings), `fastmcp` (MCP server). None are required for core
  functionality.
- No dependency on `eval()`, `exec()`, `pickle`, `subprocess` with
  `shell=True`, or any code execution primitives in the data path.
- Dependabot monitors for known vulnerabilities in optional extras.

### Input Validation

All external inputs are validated at system boundaries:

- **File paths** — `_safe_resolve()` in `apply_engine.py` and
  `_validate_path()` in `mcp/infra/workspace.py` resolve paths within
  the workspace and reject any that escape via `..` or symlinks.
- **Tar extraction** — `_is_safe_tar_member()` in `backup_restore.py`
  validates every tar member before extraction.
- **Block IDs** — validated against `[A-Z]+-[A-Za-z0-9-]+` pattern.
- **SQL queries** — FTS5 queries use parameterized statements.
- **Query strings** — capped at 8192 characters before entering any
  search engine (BM25, hybrid, FTS5, intent router).
- **MCP tool inputs** — validated by the FastMCP schema layer plus
  per-tool guards (length caps, regex patterns, range checks).

### Concurrency Safety

- **Advisory file locks** — `MindFileLock` provides cross-platform
  locking using `fcntl.flock()` on Unix and `msvcrt.locking()` on
  Windows.
- **SQLite WAL mode** — all connections use `PRAGMA journal_mode=WAL`,
  `PRAGMA busy_timeout=3000`, and a single serialised writer protected
  by `threading.Lock`.
- **Atomic writes** — apply engine writes to temp files then renames,
  preventing partial writes on crash.

### Safe Defaults

- Governance mode defaults to `detect_only` (read-only analysis)
- HTTP transport binds to `127.0.0.1` only
- Token auth enforced when `MIND_MEM_TOKEN` is set
- Proposal budget limits: 3 per run, 6 per day, 30 backlog max
- File watcher debounce at 2 seconds
- Alert webhooks may not target internal address ranges, and no configured endpoint may redirect a request
- OpenAPI schema is not served on an authenticated, routable bind

### Security-relevant environment variables

Every one of these is **env-only** and deliberately so: a workspace file
must never be able to widen its own permissions, so none of them can be
set from `mind-mem.json`.

| Variable | Effect |
|----------|--------|
| `MIND_MEM_TOKEN` | User bearer credential; an empty value does not supply a credential. Not read while `MIND_MEM_TOKENS` is set. |
| `MIND_MEM_TOKENS` | Comma-separated user credentials, each optionally ending in `\|exp=<epoch>`. `mm http-serve`, REST, MCP HTTP, gRPC and `mm ingest-serve` accept the same active set. |
| `MIND_MEM_ADMIN_TOKEN` | Admin bearer credentials. In `mm http-serve` the admin routes answer only to one of these credentials: unset, empty or comma-only, they answer 404 to every caller. |
| `MIND_MEM_HTTP_SINGLE_TIER` | `1` lets every admitted caller of `mm http-serve` use the admin routes while `MIND_MEM_ADMIN_TOKEN` is unset. It never overrides a configured admin credential. |
| `MIND_MEM_HTTP_WHOLE_CORPUS` | `1` lets each token of `mm http-serve` read the whole workspace. Without it, or with `0`, a token reads what it reads on REST and MCP HTTP: `shared`. Before 5.0.8 the whole workspace was the default. |
| `FORWARDED_ALLOW_IPS` | Address of the reverse proxy in front of REST or MCP HTTP. Only then is the client address read from `X-Forwarded-For`. |
| `MIND_MEM_ACL_DISABLED` | Opt out of the default-on ACL gate (N-01/T-002). |
| `MIND_MEM_VAULT_ALLOWLIST` | `:`-separated vault roots. `vault_scan`/`vault_sync` refuse when unset (T-006). |
| `MIND_MEM_ARCH_ALLOWLIST` | Folders that a caller over HTTP may name in the `arch_*` tools, in the form of `MIND_MEM_VAULT_ALLOWLIST`. Unset, such a caller names none. The local client of a stdio server names any path of its user. |
| `MIND_MEM_ARCH_ALLOW_ANY` | `true` opens every folder of the host to those tools over HTTP. Not recommended. |
| `MIND_MEM_VAULT_ALLOW_ANY` | Restores the pre-T-006 open vault behaviour. Not recommended. |
| `MIND_MEM_ALERT_URL_ALLOWLIST` | Comma-separated hosts alerts may be delivered to. When set it is authoritative: a publicly routable host that is not listed is still refused (T-004). |
| `MIND_MEM_RECALL_CACHE_KEY_FILE` | The key file of the Redis recall cache (default `~/.mind-mem/recall-cache.key`, created 0600). A Redis value without a good HMAC under this key is a miss. |
| `MIND_MEM_ALERT_ALLOW_ANY` | Allows alert delivery to internal address ranges — the real case being a self-hosted receiver on a private network (T-004). |
| `MIND_MEM_AUDIT_APPEND_ONLY` | `off` / `try` (default) / `require`, governing `append_only.ensure_append_only`, which applies the OS-level append-only flag (`chattr +a`, `chflags uappnd`) to an audit file (T-007). `try` attempts it and reports a refusal — unprivileged process, unsupported filesystem, a platform with no such flag — as `NOT append-only`, never as protection it does not have. `require` fails closed: the flag must be verified on read-back or `AppendOnlyUnavailable` is raised. An unrecognised value is refused rather than treated as `off`. |
| `MIND_MEM_API_DOCS` | `on`/`off`, forcing the OpenAPI surface either way regardless of bind (N-13). |
| `MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST` | Skip auth; permitted only on a loopback bind. Under a namespace ACL anonymous MCP HTTP refuses every call and REST refuses reads. |
| `MIND_MEM_GRPC_HOST` | gRPC bind interface. Non-loopback is refused unless the variable below is set. |
| `MIND_MEM_GRPC_ALLOW_INSECURE_BIND` | Accept a TLS-less gRPC bind on a routable interface (with no static token, one that asks for no credential). |

---

## Security Audit Checklist

This project has been audited (April 2026) against the following:

- [x] OWASP Top 10 for LLM Applications (2025)
- [x] No `eval()`/`exec()`/`pickle` in data paths
- [x] No `shell=True` subprocess calls
- [x] All SQL queries parameterized
- [x] All file paths validated against traversal
- [x] All tar/archive extraction validated against zip-slip
- [x] Query length caps on all search entry points
- [x] Concurrent access protected (file locks + SQLite WAL)
- [x] No hardcoded credentials in source or Compose defaults
- [x] Token auth on HTTP transport with constant-time compare
- [x] Oversized token header DoS guard
- [x] Startup warning for weak tokens (< 32 chars)
- [x] Rate limiting via per-client sliding window + proposal budgets
- [x] Error messages do not leak internal paths or stack traces to callers
- [x] Dependency audit clean for direct dependencies (indirect: see audit)

Full audit report: `SECURITY_AUDIT_2026-04.md`
