/**
 * Thin client for the mind-mem REST API (v3.2.0+).
 *
 * Pointed at http://127.0.0.1:8080 by default; override via
 * NEXT_PUBLIC_MIND_MEM_API_URL or (on the server side) the
 * MIND_MEM_API_URL env var.
 *
 * The REST API is documented at
 * docs/v3.2.0-release-notes.md and served by
 * src/mind_mem/api/rest.py.
 */

export type MindMemBlock = {
  _id: string;
  type?: string;
  Status?: string;
  Statement?: string;
  Date?: string;
  Created?: string;
  score?: number;
  truth_score?: number;
  _tier?: number;
  _graph_hop?: number;
  _prefetch?: string;
  [key: string]: unknown;
};

export type Relation = {
  subject: string;
  predicate: string;
  object: string;
};

export type TimelineEvent = {
  date: string;
  event: string;
  source_id: string;
};

export type EntityRef = {
  id: string;
  name: string;
  type: string;
};

export type EvidenceBundle = {
  query: string;
  facts: Array<{ claim: string; source_id: string; score: number }>;
  // `null` means NOT COMPUTED, which is different from "no edges". The proxy's bundle
  // adapter does not derive relations, and asserting an empty graph would be a claim it
  // has not earned.
  relations: Relation[] | null;
  // The recall attestation, carried through so a rendered answer can show its provenance.
  attestation?: unknown;
  timeline: TimelineEvent[];
  entities: EntityRef[];
  source_blocks: MindMemBlock[];
};

// SAME-ORIGIN BY DEFAULT, so requests go through the server-side proxy in
// `app/v1/[...path]/route.ts`. Defaulting to `http://127.0.0.1:8080` sent the browser
// STRAIGHT AT the API and left the proxy as dead code -- which defeated the one thing
// the proxy exists for, keeping the bearer token out of the browser. An explicit
// NEXT_PUBLIC_MIND_MEM_API_URL still wins, for the case where someone really does want
// to talk to a bare loopback API with no token.
const API_BASE_URL =
  (typeof process !== "undefined" && process.env?.NEXT_PUBLIC_MIND_MEM_API_URL) || "";

/** The console asks for its token (see `app/session/route.ts`). */
export class SignInRequired extends Error {
  constructor() {
    super("Sign in with the console token.");
    this.name = "SignInRequired";
  }
}

/** Exchange the console token for a session cookie. True when the console accepted it. */
export async function signIn(token: string): Promise<boolean> {
  const res = await fetch("/session", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token }),
  });
  return res.ok;
}

export async function recallBundle(
  query: string,
  opts: { limit?: number; signal?: AbortSignal } = {},
): Promise<EvidenceBundle> {
  const res = await fetch(`${API_BASE_URL}/v1/recall`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      limit: opts.limit ?? 10,
      format: "bundle",
    }),
    signal: opts.signal,
  });
  if (res.status === 403 && API_BASE_URL === "") throw new SignInRequired();
  if (!res.ok) {
    throw new Error(`recallBundle failed: ${res.status} ${res.statusText}`);
  }
  return (await res.json()) as EvidenceBundle;
}

export async function recallBlocks(
  query: string,
  opts: { limit?: number; signal?: AbortSignal } = {},
): Promise<MindMemBlock[]> {
  const res = await fetch(`${API_BASE_URL}/v1/recall`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      limit: opts.limit ?? 10,
      format: "blocks",
    }),
    signal: opts.signal,
  });
  if (!res.ok) {
    throw new Error(`recallBlocks failed: ${res.status} ${res.statusText}`);
  }
  const payload = (await res.json()) as { results?: MindMemBlock[] };
  return payload.results ?? [];
}

export async function getHealth(): Promise<{ status: string; workspace: string }> {
  const res = await fetch(`${API_BASE_URL}/v1/health`);
  if (!res.ok) {
    throw new Error(`health failed: ${res.status}`);
  }
  return (await res.json()) as { status: string; workspace: string };
}
