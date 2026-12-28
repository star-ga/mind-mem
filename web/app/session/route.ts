import {
  SESSION_COOKIE,
  SESSION_SECONDS,
  comesFromAnotherOrigin,
  openSession,
} from "../../lib/console-session.ts";

const MAX_TOKEN_CHARS = 4096;

async function sentToken(req: Request): Promise<string> {
  try {
    const body = (await req.json()) as { token?: unknown } | null;
    const token = body?.token;
    return typeof token === "string" && token.length <= MAX_TOKEN_CHARS ? token : "";
  } catch {
    return "";
  }
}

/** Exchange the console token for a session cookie that page script cannot read. */
export async function POST(req: Request): Promise<Response> {
  const session = comesFromAnotherOrigin(req) ? null : openSession(await sentToken(req), Date.now() / 1000);
  if (session === null) return Response.json({ error: "forbidden" }, { status: 403 });
  const secure = new URL(req.url).protocol === "https:" ? "; Secure" : "";
  return Response.json(
    { ok: true },
    {
      headers: {
        "cache-control": "no-store",
        "set-cookie": `${SESSION_COOKIE}=${session}; Path=/v1; Max-Age=${SESSION_SECONDS}; HttpOnly; SameSite=Strict${secure}`,
      },
    },
  );
}
