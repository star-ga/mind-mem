import { after, before, describe, it } from "node:test";
import assert from "node:assert/strict";
import { createServer, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { MindMemClient } from "../src/client.js";
import { MindMemAuthError, MindMemError } from "../src/errors.js";

/** What the server does with a request, by the id of the block that the client asks for. */
const ANSWERS: Record<string, (res: ServerResponse) => void> = {
  silent: () => {},
  half: (res) => {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.write('{"_id": ');
  },
  "half-401": (res) => {
    res.writeHead(401, { "Content-Type": "application/json" });
    res.write('{"error": ');
  },
  cut: (res) => {
    res.writeHead(200, { "Content-Length": "100" });
    res.write('{"_id": ');
    setTimeout(() => res.destroy(), 20);
  },
  "cut-401": (res) => {
    res.writeHead(401, { "Content-Length": "100" });
    res.write('{"error": ');
    setTimeout(() => res.destroy(), 20);
  },
  text: (res) => res.end("<html>"),
  "text-401": (res) => {
    res.writeHead(401);
    res.end("<html>");
  },
};

describe("MindMemClient — the read of the body", () => {
  let server: Server;
  let base = "";

  before(async () => {
    server = createServer((req, res) => ANSWERS[(req.url ?? "").split("/").pop() ?? ""]?.(res));
    await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
    base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  });
  after(() => {
    server.closeAllConnections();
    server.close();
  });

  async function errorOf(id: string, timeoutMs = 300): Promise<MindMemError> {
    try {
      await new MindMemClient(base, { timeoutMs }).getBlock(id);
    } catch (err) {
      assert.ok(err instanceof MindMemError, `${id}: ${(err as Error).name} is no MindMemError`);
      return err;
    }
    throw new Error(`${id}: no error`);
  }

  it("names a time limit in the body as one before the response", async () => {
    const early = await errorOf("silent");
    for (const id of ["half", "half-401"]) {
      const late = await errorOf(id);
      assert.equal(late.constructor, early.constructor, id);
      assert.equal(late.statusCode, 0, id);
      assert.equal(late.message.replace(id, "silent"), early.message, id);
    }
  });

  it("names a connection that is lost in the body", async () => {
    const lost = await errorOf("cut", 5000);
    assert.equal(lost.statusCode, 0);
    assert.match(lost.message, /^Network error reaching /);
  });

  it("names a body that is not JSON, with the status", async () => {
    const bad = await errorOf("text", 5000);
    assert.equal(bad.statusCode, 200);
    assert.match(bad.message, /not JSON/);
  });

  it("keeps the error of a status whose body cannot be read", async () => {
    for (const id of ["cut-401", "text-401"]) {
      const refused = await errorOf(id, 5000);
      assert.ok(refused instanceof MindMemAuthError, id);
      assert.equal(refused.statusCode, 401, id);
    }
  });
});
