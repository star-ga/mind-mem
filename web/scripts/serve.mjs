// Start Next.js with a console token. `package.json` names the loopback address; a later
// `--hostname` on the command line wins over it.
//
// The proxy serves nothing without MIND_MEM_CONSOLE_TOKEN, so when the operator set none,
// this start makes one and prints it for the sign-in form. It is not stored.
import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { createRequire } from "node:module";

const env = { ...process.env };
if (!env.MIND_MEM_CONSOLE_TOKEN) {
  env.MIND_MEM_CONSOLE_TOKEN = randomBytes(32).toString("hex");
  console.log(`Console token for this run (paste it into the sign-in form): ${env.MIND_MEM_CONSOLE_TOKEN}`);
}
const next = createRequire(import.meta.url).resolve("next/dist/bin/next");
const child = spawn(process.execPath, [next, ...process.argv.slice(2)], { env, stdio: "inherit" });
for (const signal of ["SIGINT", "SIGTERM"]) process.on(signal, () => child.kill(signal));
child.on("exit", (code, signal) => process.exit(code ?? (signal ? 1 : 0)));
