# MIND-Mem REST API

The REST API mirrors the MCP tool surface over HTTP/JSON. Start it with:

```bash
mm serve                        # 127.0.0.1:8080
mm serve --port 9000 --host 0.0.0.0
```

Or from Python:

```python
from mind_mem.api.rest import run
run(host="127.0.0.1", port=8080, workspace="/path/to/workspace")
```

Requires the `api` extra:

```bash
pip install 'mind-mem[api]'
```

## Base URL

```
http://127.0.0.1:8080
```

## Authentication

Set `MIND_MEM_TOKEN` for a user-scope token, `MIND_MEM_ADMIN_TOKEN` for admin scope.

```bash
export MIND_MEM_TOKEN="$(openssl rand -hex 32)"
export MIND_MEM_ADMIN_TOKEN="$(openssl rand -hex 32)"
```

`mm http-serve`, this API, MCP HTTP, gRPC and `mm ingest-serve` read one set of
tokens. `MIND_MEM_TOKENS` (comma-separated) is the user set when it is set, and
then `MIND_MEM_TOKEN` is not read; an entry may end in `|exp=<epoch>`.
`mm token rotate` prints the statements for a rotation.

Refused credentials are limited by the peer address (429 with `Retry-After`),
apart from the budget of each accepted one. Behind a reverse proxy, set
`FORWARDED_ALLOW_IPS` to the address of the proxy: only then does the server
read the client address from `X-Forwarded-For`.

Pass the token as a Bearer header:

```bash
curl -H "Authorization: Bearer $MIND_MEM_TOKEN" http://127.0.0.1:8080/v1/health
```

When no authentication is configured, the server refuses to start by default.
For local development, pass `--allow-unauthenticated-localhost`; the checked
launcher accepts that mode only on a loopback bind. Importing the ASGI `app`
directly remains fail-closed.

In that mode the server compares no credential, so every caller is the
unidentified one, whatever bearer it sends. It serves only requests whose `Host`
is its own loopback name and port, and whose `Origin`, when there is one, is the
same address; any other request gets `403`.

Admin-scope endpoints (`/v1/propose_update`, `/v1/approve_apply`, `/v1/rollback_proposal`)
require an admin credential: `MIND_MEM_ADMIN_TOKEN`, an admin-scoped API key,
or an OIDC token carrying a configured admin scope.

## Rate limiting

Per-client sliding window (default 120 req/min). Exceeding returns `429` with a `Retry-After` header.
The client is the verified credential, or the peer address where none was verified.

A request body holds at most 1 MiB (`413`).

## OpenAPI

Interactive docs at `/docs` (Swagger UI), schema at `/openapi.json`.

```bash
curl http://127.0.0.1:8080/openapi.json | jq .paths
```

---

## The stdlib HTTP transport (`mm http-serve`)

This page documents the FastAPI server (`mm serve`, `/v1/…`). mind-mem ships a
**second**, dependency-free HTTP surface — `mm http-serve`, served by
`mind_mem.http_transport` on a different path space — and it was documented
nowhere: 9 of its 11 routes appeared in no reference at all — including every
one of the five that mutate the corpus (`/consolidate`, `/clear`,
`/federation/write`, `/federation/resolve`, and `DELETE /memories/{id}`).

**Generated** from `http_transport.ROUTES`, the same tuple the dispatcher
matches against. Each route's declarations travel with it: *serves block
content* is the classification the admission sweep in
`tests/test_http_read_admission.py` measures against a quarantined canary, and
*mutates state* is what makes the dispatcher hand the handler a door identity.
`tests/test_docs_alignment.py::TestGeneratedRouteTable` fails the build when
this table and that tuple disagree.

<!-- BEGIN GENERATED: http-transport-routes — regenerate with tests/test_docs_alignment.py -->
| Method | Path | Serves block content | Mutates state |
| --- | --- | --- | --- |
| `GET` | `/status` | no | no |
| `GET` | `/memories` | yes | no |
| `GET` | `/federation/conflicts` | no | no |
| `GET` | `/federation/vclock/{tail}` | no | no |
| `POST` | `/query` | yes | no |
| `POST` | `/consolidate` | no | yes |
| `POST` | `/walkthrough` | no | no |
| `POST` | `/clear` | no | yes |
| `POST` | `/federation/write` | no | yes |
| `POST` | `/federation/resolve` | no | yes |
| `DELETE` | `/memories/{tail}` | no | yes |
<!-- END GENERATED: http-transport-routes -->

Each token reads here what it reads on REST without an ACL file: the blocks of
`shared`. `/query`, `/walkthrough` and `/memories` say so in `read_scope`, and
an `agent_id` of another agent gets a 403. Start the server with
`MIND_MEM_HTTP_WHOLE_CORPUS=1` to serve the whole workspace to each token, as it
was before 5.0.8. Under
a namespace ACL these routes answer 403; use REST or MCP HTTP there.

A query has at most 8192 characters. A body that is no plain JSON (a lone
surrogate, `NaN`, a number out of range, nesting without end) gets a 400 with
the `reason`. The limit of 120 requests in 60 seconds
(`MIND_MEM_HTTP_RATE_MAX_CALLS`, `MIND_MEM_HTTP_RATE_WINDOW_SECS`) counts for
each accepted token at each peer address, and once more for all refused
requests of an address.

A `{tail}` path is a prefix match: the remainder is passed to the handler
(a block id for `/memories/`, `/federation/vclock/`).

`DELETE /memories/{id}` answers 200 (erased), 404 (the workspace store holds no such block, and this
call changed nothing), 403 (refused before the first write, with the reason in `detail`) or 409. A 409
without `erase_incomplete` means that the record does not hold the `If-Match` digest: nothing was changed.
A 409 with `erase_incomplete` (also from `POST /clear`) is a partial erase: its fields say what was
done, and `error` says how to finish it. A delete never removes a block of a namespace: `other_copies`
names each namespace that still holds a live block of the id, and `"verified": false` says that the
reply makes no statement about such copies. See [GOVERNED_WRITES.md](GOVERNED_WRITES.md).

---

## Endpoints

### GET /v1/health

Workspace status and schema version.

```bash
curl http://127.0.0.1:8080/v1/health
```

```json
{
  "_schema_version": "1.0",
  "status": "ok",
  "schema_version": "2.1.0",
  "api_version": "5.0.8"
}
```

`api_version` is the version of the package. A request with a valid token also
gets `workspace` and `workspace_exists`.

---

### GET /v1/metrics

Prometheus exposition format (requires `mind-mem[otel]`). Returns `404` if
`prometheus_client` is not installed.

```bash
curl http://127.0.0.1:8080/v1/metrics
```

---

### POST /v1/recall

Search memory. Mirrors the `recall` MCP tool.

```bash
curl -s -X POST http://127.0.0.1:8080/v1/recall \
  -H "Authorization: Bearer $MIND_MEM_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query": "PostgreSQL schema decisions", "limit": 5, "backend": "auto"}'
```

Request body:

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `query` | string | required | 1–8192 chars |
| `limit` | int | 10 | 1–200 |
| `active_only` | bool | false | Only non-superseded blocks |
| `backend` | string | `"auto"` | `auto` \| `bm25` \| `hybrid` |
| `intended_use` | string | `""` | `summary` \| `answer` \| `governed_write`. When set the response carries an `abstention` verdict whose band scales with the use; see [computed abstention](computed-abstention.md). Unknown values are rejected (422). |

---

### GET /v1/block/{block_id}

Retrieve a single block by ID. Returns `404` if not found.

```bash
curl -s http://127.0.0.1:8080/v1/block/D-20240101-001 \
  -H "Authorization: Bearer $MIND_MEM_TOKEN"
```

---

### POST /v1/propose_update

Stage a new decision or task. **Admin scope required.**

```bash
curl -s -X POST http://127.0.0.1:8080/v1/propose_update \
  -H "Authorization: Bearer $MIND_MEM_ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "block_type": "decision",
    "statement": "Adopt Rust for the hot-path inference kernel.",
    "rationale": "2x throughput improvement measured in benchmarks.",
    "tags": "performance,infra",
    "confidence": "high"
  }'
```

Request body:

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `block_type` | string | required | `decision` \| `task` |
| `statement` | string | required | 1–500 chars |
| `rationale` | string | required | At least 8 non-whitespace characters, up to 2000 chars. A shorter one gets status 200 with an `error` in the body |
| `tags` | string | `""` | Comma-separated |
| `confidence` | string | `"medium"` | `low` \| `medium` \| `high` |

---

### POST /v1/approve_apply

Apply a staged proposal. **Admin scope required.**

```bash
curl -s -X POST http://127.0.0.1:8080/v1/approve_apply \
  -H "Authorization: Bearer $MIND_MEM_ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"proposal_id": "P-20240101-001", "dry_run": true}'
```

Set `dry_run: false` to commit. Set `proposal_digest` to the `Digest` that
`mm review --show` prints: the approval is refused, and nothing changes, when
the stored proposal is not the text that was reviewed.

---

### POST /v1/rollback_proposal

Roll back an applied proposal using its receipt timestamp.
**Admin scope required.**

```bash
curl -s -X POST http://127.0.0.1:8080/v1/rollback_proposal \
  -H "Authorization: Bearer $MIND_MEM_ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"receipt_ts": "20240101-120000", "reason": "The statement was wrong."}'
```

`reason` is required: 8 to 2000 characters. `receipt_ts` format: `YYYYMMDD-HHMMSS` (from the `approve_apply` response).

---

### GET /v1/scan

Run integrity scan (contradictions, drift, pending signals).

```bash
curl -s http://127.0.0.1:8080/v1/scan \
  -H "Authorization: Bearer $MIND_MEM_TOKEN"
```

This route and `/v1/contradictions` answer `403` (`namespace access denied`) to
a token that may not read the corpus files at the root of the workspace. Without
a namespace ACL that is every token: each reads only `shared`.

---

### GET /v1/contradictions

List detected contradictions with resolution analysis.

```bash
curl -s http://127.0.0.1:8080/v1/contradictions \
  -H "Authorization: Bearer $MIND_MEM_TOKEN"
```
