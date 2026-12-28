# @star-ga/mind-mem-client

JavaScript / TypeScript client for the [MIND-Mem](https://github.com/star-ga/mind-mem) REST API.

## Requirements

- Node.js 18+ (native `fetch`, `AbortSignal.timeout`)
- Or any modern browser

## Tests

```bash
npm test    # compiles src + test with tsconfig.test.json, then runs node --test
```

## Install

The release package is `@star-ga/mind-mem-client`, versioned with MIND-Mem.
The source manifest is private; publication uses a prebuilt staging directory
with its version derived from `pyproject.toml`. See [SDK release steps](https://github.com/star-ga/mind-mem/blob/main/sdk/release/README.md).
Publication is pending registry authentication; the source checkout is usable now.

For now, consume it from a checkout:

```bash
cd sdk/js && npm install && npm run build
```

## Quick start

```typescript
import { MindMemClient } from '@star-ga/mind-mem-client';

const client = new MindMemClient('http://localhost:8080', {
  token: process.env.MIND_MEM_TOKEN,
});

const results = await client.recall('what did we decide about Postgres?', { limit: 5 });
console.log(results.results.map(r => r.excerpt));
```

## API

### `new MindMemClient(baseUrl, options?)`

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `token` | `string` | — | Bearer token. Sent as `Authorization: Bearer` and `X-MindMem-Token`. |
| `timeoutMs` | `number` | `30000` | Per-request abort timeout. |

### Methods (read-only surface)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `recall(query, opts?)` | `POST /v1/recall` | BM25/vector/hybrid recall against stored blocks. |
| `getBlock(blockId)` | `GET /v1/block/{block_id}` | Fetch a single block by ID. |
| `listContradictions()` | `GET /v1/contradictions` | List governance-detected contradictions. |
| `health()` | `GET /v1/health` | Check server health and version. |
| `scan()` | `GET /v1/scan` | Read governance checks and counts. |

The endpoint each method calls is declared in `src/routes.ts` and checked
against `sdk/spec/openapi.json` by `tests/test_sdk_route_conformance.py`, so a
client that calls something the server does not serve fails in CI rather than
at a user's first request.

### `RecallOptions`

```typescript
interface RecallOptions {
  limit?: number;                      // default: server-side default (10)
  scoringInstant?: string;            // optional YYYY-MM-DD recency date
  activeOnly?: boolean;                // filter to active blocks only
  backend?: 'auto' | 'bm25' | 'hybrid';
}
```

## Errors

All errors extend `MindMemError` and carry `.statusCode` and `.responseBody`. A time limit or a lost connection is a
`MindMemError` with `statusCode` 0, before the response and while its body is read.

| Class | Status | Extra field |
|-------|--------|-------------|
| `MindMemAuthError` | 401 / 403 | — |
| `MindMemRateLimitError` | 429 | `.retryAfterSeconds` |
| `MindMemServerError` | 5xx | — |

```typescript
import { MindMemRateLimitError } from '@star-ga/mind-mem-client';

try {
  const result = await client.recall('postgres decisions');
} catch (err) {
  if (err instanceof MindMemRateLimitError && err.retryAfterSeconds !== null) {
    await new Promise(r => setTimeout(r, err.retryAfterSeconds * 1000));
  }
  throw err;
}
```

## Write operations

Not covered by this client yet. The server *does* serve them —
`POST /v1/propose_update`, `POST /v1/approve_apply`,
`POST /v1/rollback_proposal` and the `/v1/admin/api_keys` surface are all in
`sdk/spec/openapi.json`, and all of them require an admin-scope token. Adding
one means a new entry in `src/routes.ts` plus its method; the conformance gate
then holds it to the spec like the rest.

## License

Apache-2.0 — STARGA Inc.

## Proxy and redirects

The client calls the `fetch` of the runtime. Node and browsers decide there: Node reads the proxy variables only when it is
started with `NODE_USE_ENV_PROXY=1` or `--use-env-proxy`, and then also for a private address that `NO_PROXY` does not
list. `fetch` follows a redirect. For a server in your own network, list its address in `NO_PROXY`.
