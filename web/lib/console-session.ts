/**
 * Who may use the console proxy: a caller that proved it holds the console token.
 *
 * There are two proofs and no third way in:
 *   - `Authorization: Bearer <console token>` on the request (curl, scripts);
 *   - the session cookie that `POST /session` hands out in exchange for the token (the page).
 *
 * Every request header except these two is a claim of the caller. `Host`, `Origin` and
 * `Sec-Fetch-Site` are therefore read only to refuse a request, never to allow one.
 */
import { createHmac, timingSafeEqual } from "node:crypto";

export const SESSION_COOKIE = "mindmem_console";
export const SESSION_SECONDS = 12 * 60 * 60;

const SESSION_VALUE = /^(\d{1,12})\.([0-9a-f]{64})$/;

function consoleToken(): string {
  return process.env.MIND_MEM_CONSOLE_TOKEN ?? "";
}

/** Equality whose timing does not tell how much of the secret matched. */
export function sameSecret(sent: string, expected: string): boolean {
  if (!expected) return false;
  const a = Buffer.from(sent);
  const b = Buffer.from(expected);
  return a.length === b.length && timingSafeEqual(a, b);
}

function signature(token: string, expires: string): string {
  return createHmac("sha256", token).update(`mind-mem-console-session:${expires}`).digest("hex");
}

/** A session value for the holder of the console token, or null when `sent` is not the token. */
export function openSession(sent: string, nowSeconds: number): string | null {
  const token = consoleToken();
  if (!sameSecret(sent, token)) return null;
  const expires = String(Math.floor(nowSeconds) + SESSION_SECONDS);
  return `${expires}.${signature(token, expires)}`;
}

function cookieValue(req: Request, name: string): string {
  for (const part of (req.headers.get("cookie") ?? "").split(";")) {
    const at = part.indexOf("=");
    if (at > 0 && part.slice(0, at).trim() === name) return part.slice(at + 1).trim();
  }
  return "";
}

function hasSession(req: Request, nowSeconds: number): boolean {
  const token = consoleToken();
  const match = SESSION_VALUE.exec(cookieValue(req, SESSION_COOKIE));
  if (!token || !match) return false;
  const [, expires, sent] = match;
  return sameSecret(sent, signature(token, expires)) && Number(expires) > nowSeconds;
}

/** True when the request names another origin than the console itself. Refuses only. */
export function comesFromAnotherOrigin(req: Request): boolean {
  const site = req.headers.get("sec-fetch-site");
  if (site && site !== "same-origin" && site !== "none") return true;
  const origin = req.headers.get("origin");
  if (origin === null) return false;
  try {
    return new URL(origin).host !== (req.headers.get("host") ?? new URL(req.url).host);
  } catch {
    return true; // "null" or not a URL: not the console's own page
  }
}

export function callerIsAllowed(req: Request, nowSeconds: number = Date.now() / 1000): boolean {
  if (comesFromAnotherOrigin(req)) return false;
  const bearer = /^Bearer (.+)$/.exec(req.headers.get("authorization") ?? "")?.[1] ?? "";
  return sameSecret(bearer, consoleToken()) || hasSession(req, nowSeconds);
}
