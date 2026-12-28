/**
 * Mind Mem hook handler for OpenClaw
 *
 * - agent:bootstrap  → injects health summary into bootstrap context
 * - command:new      → runs the capture module of the installed package to extract session signals
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const MODES = new Set(["detect_only", "propose", "enforce"]);
const DATE = /^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d{1,9})?)?(Z|[+-]\d{2}:?\d{2})?)?$/;

// The workspace of the hook config, else of the process. A relative one would be the folder the gateway runs in: none.
function resolveWorkspace(event) {
  const entry = event.context?.cfg?.hooks?.internal?.entries?.["mind-mem"];
  const named = entry?.env?.MIND_MEM_WORKSPACE || entry?.workspace || process.env.MIND_MEM_WORKSPACE || "";
  return typeof named === "string" && path.isAbsolute(named) ? named : null;
}

function readJson(file) {
  try {
    return JSON.parse(fs.readFileSync(file, "utf-8"));
  } catch {
    return null; // Not there or not readable: the workspace may not be initialized
  }
}

// The state file is data of the workspace: only a known mode, a date and a count go into the context of the agent.
const asMode = (value) => (MODES.has(value) ? value : "unknown");
const asDate = (value) => (value ? (typeof value === "string" && DATE.test(value) ? value : "unknown") : "never");
const asCount = (value) => (value === undefined ? 0 : Number.isSafeInteger(value) && value >= 0 ? value : "unknown");

// Run a module of the installed package. The path of the workspace is one argument, never shell text.
function runModule(workspace, args, timeout) {
  const pythonPath = (process.env.PYTHONPATH || "").split(path.delimiter).filter((entry) => path.isAbsolute(entry));
  try {
    execFileSync("python3", ["-P", "-m", ...args], {
      timeout,
      stdio: "pipe",
      env: { ...process.env, MIND_MEM_WORKSPACE: workspace, PYTHONPATH: pythonPath.join(path.delimiter) },
    });
  } catch {
    // Non-fatal — capture failures shouldn't block /new
  }
}

const handler = async (event) => {
  const workspace = resolveWorkspace(event);
  if (!workspace) return;

  if (event.type === "agent" && event.action === "bootstrap") {
    // Inject health summary into bootstrap context
    const state = readJson(path.join(workspace, "memory", "intel-state.json"));
    if (!state) return;
    const mode = asMode(state.governance_mode || state.self_correcting_mode);
    const contradictions = asCount(state.counters?.contradictions_open);
    const drift = asCount(state.counters?.drift_signals_open);
    const summary = `mind-mem health: mode=${mode} last_scan=${asDate(state.last_scan)} contradictions=${contradictions} drift=${drift}`;

    // Push into bootstrap files if context supports it
    if (Array.isArray(event.context?.bootstrapFiles)) {
      event.context.bootstrapFiles.push({ path: "mind-mem-health", content: summary, type: "system" });
    } else {
      event.messages.push(summary);
    }
    return;
  }

  if (event.type === "command" && event.action === "new") {
    // The same switch as hooks/session-end.sh
    if (readJson(path.join(workspace, "mind-mem.json"))?.auto_capture === false) return;
    runModule(workspace, ["mind_mem.capture", workspace], 10_000);
  }
};

export default handler;
