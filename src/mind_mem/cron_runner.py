#!/usr/bin/env python3
"""mind-mem Cron Runner — single entry point for all periodic jobs. Zero external deps.

Reads workspace config (mind-mem.json) for feature toggles, then dispatches
to the appropriate script(s) via subprocess.

Jobs:
  transcript_scan  — scan recent transcripts for signals
  entity_ingest    — extract entities from signals/logs
  intel_scan       — contradiction detection, drift analysis, briefings
  session_summary  — OPT-IN. Summarise recent transcripts into
                     summaries/daily/*.md + a linking signal. OFF unless
                     ``auto_ingest.session_summary`` is true.
  all              — run all enabled jobs sequentially

Usage:
    python3 -m mind_mem.cron_runner /path/to/workspace --job all
    python3 -m mind_mem.cron_runner /path/to/workspace --job transcript_scan
    python3 -m mind_mem.cron_runner --install-cron

Exit codes: 0 = every dispatched job succeeded, 1 = at least one job failed,
2 = the workspace config exists but could not be read (nothing was dispatched).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess  # nosec B404 — subprocess is used with a fixed argument list (shell=False) for scheduled internal jobs
import sys
import time

from .file_share import read_text
from .module_spawn import module_command
from .observability import get_logger, metrics
from .storage.corpus_files import cli_door
from .transcript_capture import SCAN_NOTE

_log = get_logger("cron_runner")

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))

# Package the job modules live in. Jobs are invoked as ``python -m PACKAGE.<module>``
# rather than as bare script paths, so their intra-package relative imports
# (``from .block_parser import ...``) resolve. ``__package__`` is ``mind_mem``
# when this module is imported normally; fall back to the literal name for the
# ``python cron_runner.py`` edge case.
PACKAGE = __package__ or "mind_mem"

# ---------------------------------------------------------------------------
# Job definitions: name -> (module, extra_args, config_toggle)
#
# ``module`` is the package-relative module name (no ``.py`` suffix, no path).
# Each module is a package module that uses relative imports, so it MUST be run
# via ``python -m mind_mem.<module>`` — running it as a bare script path raises
# ``ImportError: attempted relative import with no known parent package``.
# Note: the ``transcript_scan`` job lives in the ``transcript_capture`` module,
# so the job name and module name deliberately differ.
# ---------------------------------------------------------------------------

JOB_DEFS: dict[str, tuple[str, list[str], str]] = {
    "transcript_scan": (
        "transcript_capture",
        ["--scan-recent", "--days", "1"],
        "transcript_scan",
    ),
    "entity_ingest": (
        "entity_ingest",
        [],
        "entity_ingest",
    ),
    "intel_scan": (
        "intel_scan",
        [],
        "intel_scan",
    ),
}

ALL_JOBS = list(JOB_DEFS.keys())

# ---------------------------------------------------------------------------
# Opt-in jobs: same shape, OFF unless the workspace config says otherwise.
#
# Deliberately a SECOND table rather than a fourth row in ``JOB_DEFS``.
# ``JOB_DEFS`` is "what a tick runs", and ``ALL_JOBS`` is derived from it —
# a job that is off by default does not belong in either, or `--job all`
# would grow a "skipped" line on every workspace that never asked for it.
# Splitting the tables is what keeps flag-OFF behaviour byte-identical:
# with no config, ``main`` dispatches exactly ``ALL_JOBS``, prints exactly
# the lines it printed before, and logs nothing about the opt-in job.
#
# ``session_summary`` is an INGEST DOOR: it reads Claude Code transcripts
# from OUTSIDE the workspace (``~/.claude/projects``) and derives content
# from them. Both of its writes are admitted under
# ``IngestTier.AUTO_CAPTURE``, so what it produces lands ``Status: pending``
# and is not recallable until a governance proposal releases it — but a
# door that reads the operator's whole transcript history is still an
# opt-in, not a default.
# ---------------------------------------------------------------------------

OPT_IN_JOB_DEFS: dict[str, tuple[str, list[str], str]] = {
    "session_summary": (
        "session_summarizer",
        ["--scan-recent", "--days", "1"],
        "session_summary",
    ),
}

OPT_IN_JOBS = list(OPT_IN_JOB_DEFS.keys())

#: Every job this runner can dispatch, default-on and opt-in alike. Lookup
#: only — enablement is decided by :func:`is_job_enabled`, never by
#: membership here.
KNOWN_JOBS: dict[str, tuple[str, list[str], str]] = {**JOB_DEFS, **OPT_IN_JOB_DEFS}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def load_config(workspace: str) -> dict:
    """Load mind-mem.json from workspace. Returns defaults if missing/unreadable.

    A ``{}`` return is deliberately ambiguous — it means "no config to apply",
    which is the right *default* but the wrong *fail direction* for a file that
    exists and could not be parsed. Callers that act on the config must ask
    :func:`config_read_error` first.
    """
    config_path = os.path.join(workspace, "mind-mem.json")
    try:
        return dict(json.loads(read_text(config_path)))
    except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        _log.warning("config_load_failed", path=config_path, error=str(exc))
        return {}


def config_read_error(workspace: str) -> str | None:
    """Why the workspace config could not be read, or ``None`` when it is fine.

    An **absent** config is not an error: the built-in defaults apply and every
    job runs, which is what a fresh workspace wants. A config that **exists but
    does not parse** is a different state entirely, and ``load_config`` cannot
    tell the two apart — both come back as ``{}``, and ``{}`` reads as
    "everything enabled". An operator who disabled a job and later left a
    trailing comma in the file would get every job spawned on the next tick:
    the exact opposite of the configuration on disk, reported as success.

    The runner uses this to fail closed — an unreadable toggle file means run
    nothing, not run everything.
    """
    config_path = os.path.join(workspace, "mind-mem.json")
    if not os.path.isfile(config_path):
        return None
    try:
        parsed = json.loads(read_text(config_path))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return f"{type(exc).__name__}: {exc}"
    if not isinstance(parsed, dict):
        return f"top-level JSON value is {type(parsed).__name__}, expected an object"
    return None


def is_job_enabled(config: dict, job_name: str) -> bool:
    """Check if a job is enabled in the auto_ingest config section.

    The per-job default depends on which table the job came from: the three
    jobs in :data:`JOB_DEFS` default to ON (unchanged), and everything in
    :data:`OPT_IN_JOB_DEFS` defaults to OFF. An ingest door must be asked
    for by name — ``auto_ingest.session_summary: true`` — not acquired by
    upgrading.
    """
    auto_ingest = config.get("auto_ingest", {})
    if not isinstance(auto_ingest, dict):
        return False  # a section that is no object: its jobs are off
    # If auto_ingest.enabled is explicitly false, nothing runs
    if not auto_ingest.get("enabled", True):
        return False
    # Check individual toggle. Default ON for a default-on job, OFF for an
    # opt-in one.
    default = job_name not in OPT_IN_JOB_DEFS
    return bool(auto_ingest.get(job_name, default))


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run_job(job_name: str, workspace: str) -> dict:
    """Run a single job. Returns result dict with status and details.

    Jobs are invoked as ``python -m mind_mem.<module>`` (not as bare script
    paths) so the job modules' intra-package relative imports resolve. Running
    them as a top-level script raised ``ImportError: attempted relative import
    with no known parent package``, which silently broke every daemon tick.
    """
    module, extra_args, _ = KNOWN_JOBS[job_name]
    # Validate the module file actually exists in the package before invoking,
    # so a missing/renamed module fails fast with a clear error instead of a
    # generic subprocess non-zero exit.
    module_path = os.path.join(SCRIPTS_DIR, f"{module}.py")
    if not os.path.isfile(module_path):
        _log.error("script_not_found", job=job_name, path=module_path)
        return {"job": job_name, "status": "error", "error": f"script not found: {module_path}"}

    job = module_command(f"{PACKAGE}.{module}", workspace, *extra_args)  # -P: a mind_mem/ in the cwd is not imported
    _log.info("job_start", job=job_name, cmd=" ".join(job.argv))

    start = time.monotonic()
    try:
        result = subprocess.run(  # nosec B603 — argv is [sys.executable, "-P", "-m", "mind_mem.<module>", workspace] + extra_args; module is a fixed package-internal name from JOB_DEFS validated to exist under SCRIPTS_DIR; shell=False (default)
            job.argv,
            stdin=subprocess.DEVNULL,
            timeout=120,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=job.env,
        )
        elapsed_ms = (time.monotonic() - start) * 1000
        metrics.observe(f"job_{job_name}_ms", elapsed_ms)

        if result.returncode == 0:
            metrics.inc(f"job_{job_name}_ok")
            _log.info("job_complete", job=job_name, returncode=0, duration_ms=round(elapsed_ms, 1))
            return {"job": job_name, "status": "ok", "duration_ms": round(elapsed_ms, 1)}
        else:
            metrics.inc(f"job_{job_name}_fail")
            stderr_tail = (result.stderr or "")[-500:]
            _log.error("job_failed", job=job_name, returncode=result.returncode, stderr=stderr_tail)
            return {
                "job": job_name,
                "status": "failed",
                "returncode": result.returncode,
                "stderr": stderr_tail,
            }

    except subprocess.TimeoutExpired:
        elapsed_ms = (time.monotonic() - start) * 1000
        metrics.inc(f"job_{job_name}_timeout")
        _log.error("job_timeout", job=job_name, timeout_s=120)
        return {"job": job_name, "status": "timeout"}

    except Exception as exc:
        metrics.inc(f"job_{job_name}_error")
        _log.error("job_exception", job=job_name, error=str(exc))
        return {"job": job_name, "status": "error", "error": str(exc)}


# ---------------------------------------------------------------------------
# Crontab installer
# ---------------------------------------------------------------------------


def print_cron_instructions(workspace: str) -> None:
    """Print crontab entries for all jobs.

    Emits the module form (not a bare script path) so the cron-installed jobs
    run under the package context, built by :func:`module_command` like every
    spawn of our own module: this interpreter with ``-P`` (a ``mind_mem/`` in
    the cron job's working directory is not imported), and ``PYTHONPATH``
    set to the folder of this ``mind_mem`` package.
    """
    ws = os.path.abspath(workspace)
    print("# mind-mem auto-ingestion (add to crontab with: crontab -e)")
    print(f"# transcript_scan: {SCAN_NOTE}")
    for schedule, job in (("0 */6 * * *", "transcript_scan"), ("0 3 * * *", "entity_ingest"), ("0 3 * * *", "intel_scan")):
        cmd = module_command(f"{PACKAGE}.cron_runner", ws, "--job", job, env={})
        print(f"{schedule} PYTHONPATH={shlex.quote(cmd.env['PYTHONPATH'])} {shlex.join(cmd.argv)} 2>&1 | logger -t mind-mem")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="mind-mem periodic job runner")
    parser.add_argument("workspace", nargs="?", default=".", help="workspace path (default: cwd)")
    parser.add_argument("--job", choices=ALL_JOBS + OPT_IN_JOBS + ["all"], default="all", help="which job to run")
    parser.add_argument("--install-cron", action="store_true", help="print crontab install instructions")
    with cli_door((args := parser.parse_args()).workspace):  # a failed start: ERROR, the cause and the workspace on stderr, exit 1
        workspace = os.path.abspath(args.workspace)

        if args.install_cron:
            print_cron_instructions(workspace)
            return 0

        # Fail closed: a config file that exists but cannot be parsed must not be
        # treated as "no config" (which enables every job). Dispatching 120s-budget
        # subprocesses against a configuration nobody could read is the wrong
        # direction for a toggle file whose whole purpose is to say what NOT to run.
        cfg_error = config_read_error(workspace)
        if cfg_error is not None:
            _log.error("config_unreadable", workspace=workspace, error=cfg_error)
            print(
                f"mind-mem cron: refusing to run — {os.path.join(workspace, 'mind-mem.json')} "
                f"exists but could not be read ({cfg_error}). No jobs dispatched."
            )
            return 2

        config = load_config(workspace)
        # `all` means every default-on job, plus any opt-in job the workspace has
        # explicitly enabled. An opt-in job that is off is not appended and not
        # reported as skipped: probing the flag must leave no trace, or "off" is
        # observable and the flag-off path is no longer byte-identical.
        if args.job == "all":
            jobs = ALL_JOBS + [name for name in OPT_IN_JOBS if is_job_enabled(config, name)]
        else:
            jobs = [args.job]

        _log.info("cron_run_start", workspace=workspace, jobs=jobs)

        results = []
        for job_name in jobs:
            if not is_job_enabled(config, job_name):
                _log.info("job_skipped", job=job_name, reason="disabled in config")
                results.append({"job": job_name, "status": "skipped"})
                continue
            if "--scan-recent" in (JOB_DEFS.get(job_name) or OPT_IN_JOB_DEFS[job_name])[1]:
                print(f"{job_name}: {SCAN_NOTE}")
            results.append(run_job(job_name, workspace))

        # Summary
        ok = sum(1 for r in results if r["status"] == "ok")
        failed = sum(1 for r in results if r["status"] in ("failed", "error", "timeout"))
        skipped = sum(1 for r in results if r["status"] == "skipped")

        _log.info("cron_run_complete", total=len(results), ok=ok, failed=failed, skipped=skipped)

        print(f"\nmind-mem cron: {ok} ok, {failed} failed, {skipped} skipped (of {len(results)} jobs)")
        for r in results:
            marker = {"ok": "+", "skipped": "-", "failed": "!", "error": "!", "timeout": "!"}
            print(f"  [{marker.get(r['status'], '?')}] {r['job']}: {r['status']}")

        return 1 if failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
