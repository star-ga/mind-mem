# MIND-Mem web console

Thin Next.js client for the MIND-Mem REST API (v3.2.0+). Shows a
force-directed graph of blocks + their cross-references, a
chronological timeline of dated events, and a facts panel — all
derived from a single `recall(format="bundle")` call.

## Quick start

```bash
cd web
pnpm install   # or npm install
pnpm dev       # or npm run dev  → http://localhost:3000
```

Set the API URL if MIND-Mem isn't on localhost:8080:

```bash
NEXT_PUBLIC_MIND_MEM_API_URL=http://mind-mem.internal:8080 pnpm dev
```

## Architecture

- `app/page.tsx` — single-page console, submit a query, render the
  three panels.
- `components/GraphView.tsx` — d3-force simulation over the block
  graph. Nodes are coloured by `Status`; edges by predicate
  (`supersedes`/`depends_on`/`cites`/etc.).
- `components/TimelineView.tsx` — ordered dated events.
- `components/FactList.tsx` — extracted claims with confidence.
- `lib/api.ts` — typed client for `/v1/recall` (blocks + bundle
  formats) and `/v1/health`.

No state management library — React hooks are enough for the current
scope. When drift heatmap and contradiction graph views land they can
share a bundle via context or a fetcher like TanStack Query.

## Alternative to Obsidian

MIND-Mem v3.2.0 emits `[[wikilinks]]` on `vault_sync` so an Obsidian-
mounted vault gets graph + backlinks for free. This web app exists
for non-Obsidian deployments (headless servers, compliance-only
viewers, multi-tenant consoles in v4.0).

## Status

v3.3.0 scaffold. Landed in commits for the v3.3.0 "Other" section
of the MIND-Mem roadmap. Ship order for follow-up PRs:

1. Drift heatmap (reads `/v1/contradictions` + `/v1/scan`).
2. Per-tenant console (v4.0 — consumes `tenant_audit` summaries).
3. Evidence-bundle export to CSV / JSONL.
4. Keyboard shortcuts + search-within-bundle filter.

## Who may call the proxy

`app/v1/[...path]/route.ts` holds a bearer token for the mind-mem API and forwards with its
authority, so it is a privilege boundary. The rules are:

- **Every caller proves that it holds `MIND_MEM_CONSOLE_TOKEN`**, on every bind, loopback too.
  There is no request that is served without that proof.
- **The console page** asks for the token once. `POST /session` exchanges it for a session
  cookie that page script cannot read (`HttpOnly`, `SameSite=Strict`, 12 hours). The cookie holds
  an expiry time and a signature, not the token. A new console token ends every session.
- **Scripts** send `Authorization: Bearer $MIND_MEM_CONSOLE_TOKEN`.
- **`Host`, `Origin` and `Sec-Fetch-Site` never allow a request.** The caller fills them in, so
  they are used only to refuse: a request of another origin is refused even with a valid proof.

`npm run dev` and `npm start` bind `127.0.0.1`. When `MIND_MEM_CONSOLE_TOKEN` is not set they make
one for that run and print it. To listen more widely, set the token yourself, put TLS in front, and
add `-- --hostname <address>`. A direct `next start` makes no token: without `MIND_MEM_CONSOLE_TOKEN`
it answers every request to the API with 403, and nobody can sign in.

Do NOT put the API token in a `NEXT_PUBLIC_` variable — that ships it to the browser, which is
the one thing the proxy exists to prevent.

```bash
export MIND_MEM_TOKEN="<the mind-mem API token>"          # forwarded upstream
export MIND_MEM_API_ORIGIN="http://127.0.0.1:8080"        # matches `mm serve --port`
export MIND_MEM_CONSOLE_TOKEN="$(openssl rand -hex 32)"   # sign in with it; scripts send it
npm run dev
```

Browser requests reach the proxy because `NEXT_PUBLIC_MIND_MEM_API_URL` is unset by default,
which makes them same-origin. Setting it to the API directly bypasses the proxy and ships no
token — fine for a bare loopback API with authentication off, wrong for anything else.

Path segments are decoded fully and then checked against an allowlist before being forwarded.
A single, double or triple-encoded `..` is rejected: `%252e%252e` survives one decode as
`%2e%2e` and then becomes `..`, which was a working escape past the `/v1/` prefix.
