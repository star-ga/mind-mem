// The console proxy adds the API token to what it forwards, so a caller proves that it holds
// the console token first. No other request header stands in for that proof.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { beforeEach, test } from "node:test";

const CONSOLE = "c".repeat(64);
process.env.MIND_MEM_TOKEN = "server-side-token";
process.env.MIND_MEM_CONSOLE_TOKEN = CONSOLE;
process.env.MIND_MEM_API_ORIGIN = "http://127.0.0.1:8080";

let forwarded = [];
globalThis.fetch = async (url, init) => {
  forwarded.push({ url, authorization: init.headers.get("authorization") });
  return Response.json({ results: [] });
};
const proxy = await import("../app/v1/[...path]/route.ts");
const session = await import("../app/session/route.ts").catch(() => null);

const URL_OF = "http://127.0.0.1:3000";
const HOST = { host: "127.0.0.1:3000" };
beforeEach(() => {
  forwarded = [];
  process.env.MIND_MEM_CONSOLE_TOKEN = CONSOLE;
});

function call(method, headers = {}) {
  const body = method === "POST" ? "{}" : undefined;
  const req = new Request(`${URL_OF}/v1/health`, { method, headers: { ...HOST, ...headers }, body });
  return proxy[method](req, { params: Promise.resolve({ path: ["health"] }) });
}

function signIn(token, headers = {}) {
  const init = { method: "POST", headers: { ...HOST, ...headers }, body: JSON.stringify({ token }) };
  return session.POST(new Request(`${URL_OF}/session`, init));
}

for (const method of ["GET", "POST", "DELETE"]) {
  for (const site of [undefined, "same-origin", "none", "same-site", "cross-site"]) {
    test(`${method} with no proof and Sec-Fetch-Site ${site} is refused`, async () => {
      const reply = await call(method, site ? { "sec-fetch-site": site } : {});
      assert.equal(reply.status, 403);
      assert.equal(forwarded.length, 0);
    });
  }
  test(`${method} with the console token is forwarded with the API token`, async () => {
    assert.equal((await call(method, { authorization: `Bearer ${CONSOLE}` })).status, 200);
    assert.equal(forwarded[0].authorization, "Bearer server-side-token");
  });
}

test("a wrong console token is refused", async () => {
  assert.equal((await call("GET", { authorization: "Bearer no" })).status, 403);
});

test("the page signs in once and then sends only its cookie", async () => {
  const reply = await signIn(CONSOLE, { "sec-fetch-site": "same-origin", origin: URL_OF });
  assert.equal(reply.status, 200);
  const cookie = reply.headers.get("set-cookie");
  assert.match(cookie, /HttpOnly/);
  assert.match(cookie, /SameSite=Strict/);
  assert.ok(!cookie.includes(CONSOLE));
  const sent = { cookie: `other=1; ${cookie.split(";")[0]}` };
  assert.equal((await call("POST", { ...sent, "sec-fetch-site": "same-origin", origin: URL_OF })).status, 200);
  assert.equal((await call("POST", { ...sent, "sec-fetch-site": "same-site" })).status, 403);
  assert.equal((await call("POST", { ...sent, "sec-fetch-site": "cross-site" })).status, 403);
  assert.equal((await call("POST", { ...sent, origin: "http://127.0.0.1:4000" })).status, 403);
  assert.equal((await call("POST", { ...sent, origin: "null" })).status, 403);
  process.env.MIND_MEM_CONSOLE_TOKEN = "d".repeat(64);
  assert.equal((await call("GET", sent)).status, 403);
});

test("a session value that is changed, or too old, is refused", async () => {
  const { callerIsAllowed, SESSION_SECONDS } = await import("../lib/console-session.ts");
  const value = (await signIn(CONSOLE)).headers.get("set-cookie").split(";")[0];
  const req = (cookie) => new Request(`${URL_OF}/v1/health`, { headers: { ...HOST, cookie } });
  const now = Date.now() / 1000;
  assert.equal(callerIsAllowed(req(value), now), true);
  assert.equal(callerIsAllowed(req(value), now + SESSION_SECONDS + 5), false);
  const [name, expires, mac] = value.split(/[=.]/);
  assert.equal(callerIsAllowed(req(`${name}=${Number(expires) + 9999}.${mac}`), now), false);
  assert.equal(callerIsAllowed(req(`${name}=${expires}.${"0".repeat(64)}`), now), false);
});

test("sign-in refuses a wrong token and a request of another page", async () => {
  assert.equal((await signIn("no")).status, 403);
  assert.equal((await signIn("")).status, 403);
  assert.equal((await signIn(7)).status, 403);
  assert.equal((await signIn(CONSOLE, { "sec-fetch-site": "cross-site" })).status, 403);
  assert.equal((await signIn(CONSOLE, { origin: "http://other.example" })).status, 403);
});

test("with no console token configured nothing is served", async () => {
  process.env.MIND_MEM_CONSOLE_TOKEN = "";
  for (const headers of [{}, { "sec-fetch-site": "same-origin" }, { authorization: "Bearer " }]) {
    assert.equal((await call("GET", headers)).status, 403);
  }
  assert.equal((await signIn("")).status, 403);
});

test("the start scripts bind the loopback address", () => {
  const { scripts } = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));
  for (const name of ["dev", "start"]) assert.match(scripts[name], /--hostname 127\.0\.0\.1(\s|$)/);
});
