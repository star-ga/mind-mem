import { callerIsAllowed } from "../../../lib/console-session.ts";

/**
 * Server-side proxy to the mind-mem REST API.
 *
 * The browser client (lib/api.ts) sends no credentials, but a non-loopback
 * mind-mem bind refuses unauthenticated requests. Proxying here keeps the
 * bearer token server-side instead of shipping it to the browser, and makes
 * the API same-origin so no CORS handling is needed.
 *
 * Env: MIND_MEM_API_ORIGIN (default http://127.0.0.1:8080, matching `mm serve`),
 * MIND_MEM_TOKEN (forwarded upstream), MIND_MEM_CONSOLE_TOKEN (proves the caller).
 */

// 8080 matches `mm serve --port`'s default. The previous 18795 pointed at a port
// nothing listens on out of the box, so the console failed to reach a correctly
// started server.
const API_ORIGIN = process.env.MIND_MEM_API_ORIGIN ?? "http://127.0.0.1:8080";
const TOKEN = process.env.MIND_MEM_TOKEN ?? "";

// This route holds a bearer token and forwards with its authority, so it is a privilege
// boundary. Every caller proves that it holds MIND_MEM_CONSOLE_TOKEN: a script sends it as a
// bearer, the console page exchanges it once for a session cookie (`app/session/route.ts`).
// A request header that the caller fills in itself (`Host`, `Origin`, `Sec-Fetch-Site`) can
// refuse a request and can never allow one. The rules are in `lib/console-session.ts`.

// Full decoding BEFORE validation, then a strict allowlist.
//
// The first version tested the segment for `.`/`..`/`/`/`\\` as handed over. That is not
// enough: a DOUBLE-ENCODED segment (`%252e%252e`) survives one decode as `%2e%2e` and then
// decodes again to `..`, which was reproduced as a working escape past the `/v1/` prefix.
// So decode repeatedly until the string stops changing (bounded, because a decode loop on
// attacker input is itself a denial-of-service surface), and only then check.
//
// The final check is an ALLOWLIST rather than a blocklist. A blocklist has to anticipate
// every encoding; an allowlist only has to describe what a legitimate path segment is.
function decodeFully(seg: string): string | null {
  let cur = seg;
  for (let i = 0; i < 4; i += 1) {
    let next: string;
    try {
      next = decodeURIComponent(cur);
    } catch {
      return null; // malformed escape: not a segment we should guess at
    }
    if (next === cur) return cur;
    cur = next;
  }
  return null; // still changing after 4 rounds — refuse rather than keep unwrapping
}

const SAFE_SEGMENT = /^[A-Za-z0-9._~-]+$/;

function pathIsSafe(path: string[]): boolean {
  return path.every((raw) => {
    const seg = decodeFully(raw);
    if (seg === null) return false;
    if (seg === "." || seg === "..") return false;
    return SAFE_SEGMENT.test(seg);
  });
}

async function proxy(req: Request, path: string[]): Promise<Response> {
  if (!callerIsAllowed(req)) {
    return Response.json({ error: "forbidden" }, { status: 403 });
  }
  if (!pathIsSafe(path)) {
    return Response.json({ error: "invalid path segment" }, { status: 400 });
  }
  const incoming = new URL(req.url);
  // Decoded segments, so the URL we build is the one we validated — forwarding the raw
  // form would let an encoding we accepted mean something different upstream.
  const safe = path.map((seg) => decodeFully(seg) as string);
  const target = `${API_ORIGIN}/v1/${safe.join("/")}${incoming.search}`;

  const headers = new Headers();
  const contentType = req.headers.get("content-type");
  if (contentType) headers.set("content-type", contentType);
  if (TOKEN) headers.set("authorization", `Bearer ${TOKEN}`);

  const body = req.method === "GET" || req.method === "HEAD" ? undefined : await req.text();

  const upstream = await fetch(target, { method: req.method, headers, body });
  const payload = await upstream.text();

  // The REST layer ignores `format: "bundle"` and always answers with
  // {results, attestation}, but lib/api.ts expects an EvidenceBundle.
  // Project one here so the console renders instead of showing blanks.
  // PARSE the request and read its `format` field. The previous test was
  // `body.includes('"bundle"')` — a substring match over the RAW REQUEST BODY, so the
  // QUERY TEXT decided the response shape: `{"query":"bundle","format":"blocks"}`
  // returned a bundle despite asking for blocks. A caller's data must never select a
  // code path meant for its parameters.
  let wantsBundle = false;
  if (body) {
    try {
      wantsBundle = (JSON.parse(body) as { format?: unknown }).format === "bundle";
    } catch {
      wantsBundle = false; // unparseable body: do not guess at an intent
    }
  }
  if (upstream.ok && safe.join("/") === "recall" && wantsBundle) {
    try {
      return Response.json(toBundle(JSON.parse(payload)));
    } catch {
      /* fall through to the raw payload */
    }
  }

  return new Response(payload, {
    status: upstream.status,
    headers: { "content-type": upstream.headers.get("content-type") ?? "application/json" },
  });
}

type RecallResult = {
  _id?: string;
  type?: string;
  score?: number;
  excerpt?: string;
  tags?: string;
  Date?: string;
};

function headline(excerpt: string): string {
  for (const line of excerpt.split("\n")) {
    const text = line.replace(/^#+\s*/, "").trim();
    if (text) return text;
  }
  return "";
}

function toBundle(raw: {
  query?: string;
  results?: RecallResult[];
  attestation?: unknown;
}) {
  const results = raw.results ?? [];
  return {
    query: raw.query ?? "",
    // CARRIED THROUGH, not dropped. The attestation is the evidence that a recall is
    // reproducible — config hash, results digest, which legs ran, which degraded. An
    // adapter that discards it shows the caller an answer with no provenance, which for
    // this product is the one thing the console must not do. It was being silently
    // dropped here.
    attestation: raw.attestation ?? null,
    facts: results.map((r) => ({
      claim: headline(r.excerpt ?? ""),
      source_id: r._id ?? "",
      // `score`, NOT `confidence`. A retrieval score is a ranking quantity (BM25/RRF,
      // unbounded, not on [0,1]), so projecting it into a field named `confidence`
      // invented a probability the system never computed -- and the console multiplied
      // it by 100, so a score of 17 displayed as "1700%". Passed through under its real
      // name so the UI shows what it actually is.
      score: r.score ?? 0,
    })),
    // `null`, NOT `[]`. An empty array asserts "this graph has no edges"; this adapter
    // simply does not compute them. Saying "absent" lets the console render "not
    // available" instead of an authoritative-looking empty graph.
    relations: null,
    timeline: results
      .filter((r) => r.Date)
      .map((r) => ({
        date: r.Date as string,
        event: headline(r.excerpt ?? ""),
        source_id: r._id ?? "",
      })),
    entities: results.map((r) => ({
      id: r._id ?? "",
      name: headline(r.excerpt ?? ""),
      type: r.type ?? "unknown",
    })),
    source_blocks: results.map((r) => ({
      _id: r._id ?? "",
      type: r.type,
      Statement: headline(r.excerpt ?? ""),
      Date: r.Date,
      score: r.score,
    })),
  };
}

export async function GET(req: Request, ctx: { params: Promise<{ path: string[] }> }) {
  return proxy(req, (await ctx.params).path);
}

export async function POST(req: Request, ctx: { params: Promise<{ path: string[] }> }) {
  return proxy(req, (await ctx.params).path);
}

export async function DELETE(req: Request, ctx: { params: Promise<{ path: string[] }> }) {
  return proxy(req, (await ctx.params).path);
}
