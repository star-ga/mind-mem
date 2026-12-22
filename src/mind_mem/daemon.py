"""Background daemon — `mm daemon` (v3.9.0 candidate).

A long-lived process that schedules mind-mem's periodic tasks
internally without an external cron / systemd timer. Runs each
configured job on its own interval thread and survives transient
errors. SIGINT / SIGTERM shuts down cleanly.

Configurable intervals live under the ``daemon`` block of
``mind-mem.json``::

    {
      "daemon": {
        "enabled": true,
        "dream_cycle":     { "auto_interval_seconds": 1800,  "dry_run": false },
        "intel_scan":      { "auto_interval_seconds": 21600 },
        "entity_ingest":   { "auto_interval_seconds": 21600 },
        "transcript_scan": { "auto_interval_seconds": 3600  },
        "session_summary": { "auto_interval_seconds": 0     }
      }
    }

Any task whose ``auto_interval_seconds`` is ``0`` or unset is
skipped. The daemon refuses to start if every task is disabled.

Usage::

    mm daemon                 # blocks, runs internally scheduled jobs
    mm daemon --dry-run       # log what would run, do not execute
    mm daemon --once          # run every enabled task once and exit
"""

from __future__ import annotations

import json
import logging
import os
import signal
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from .storage.corpus_files import start_reader
from .storage.refusal import StoreRefused
from .v4.backpressure import any_overloaded as _bp_any_overloaded

__all__ = [
    "DEFAULT_INTERVALS",
    "Daemon",
    "load_daemon_config",
    "run_daemon",
]

_log = logging.getLogger("mind_mem.daemon")

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

# Conservative defaults — jobs that hit disk every interval so the
# operator should opt in by editing config explicitly. Setting them all
# to 0 makes the daemon a no-op (which is the right default for tests
# and CI workspaces).
DEFAULT_INTERVALS: dict[str, int] = {
    "dream_cycle": 0,
    "intel_scan": 0,
    "entity_ingest": 0,
    "transcript_scan": 0,
    # An INGEST DOOR, and the only reason it is safe to list here at all is
    # that 0 means OFF: the operator has to write an interval before a single
    # transcript is read. It reads Claude Code transcripts from OUTSIDE the
    # workspace and derives blocks from them; both of its writes are admitted
    # under IngestTier.AUTO_CAPTURE, so the derived content lands
    # `Status: pending` and recall withholds it until a proposal releases it.
    "session_summary": 0,
}

_MIN_INTERVAL_SECONDS = 60  # Prevent foot-gun "every second" misconfig.


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskConfig:
    """Per-task daemon configuration."""

    name: str
    interval_seconds: int
    extras: dict[str, Any]

    @property
    def enabled(self) -> bool:
        return self.interval_seconds > 0


def load_daemon_config(workspace: str) -> tuple[bool, list[TaskConfig]]:
    """Load ``daemon`` block from ``mind-mem.json``.

    Returns ``(enabled, [TaskConfig...])``. ``enabled`` is the global
    ``daemon.enabled`` flag (defaults to ``True`` when the daemon block
    is present at all). Tasks default to disabled (interval=0).
    """
    config_path = os.path.join(os.path.abspath(workspace), "mind-mem.json")
    raw: dict[str, Any] = {}
    if os.path.isfile(config_path):
        try:
            with open(config_path, encoding="utf-8") as fh:
                raw = json.load(fh) or {}
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            raw = {}

    daemon_cfg = raw.get("daemon", {}) if isinstance(raw, dict) else {}
    if not isinstance(daemon_cfg, dict):
        daemon_cfg = {}

    enabled = bool(daemon_cfg.get("enabled", True))

    tasks: list[TaskConfig] = []
    for name, default_interval in DEFAULT_INTERVALS.items():
        task_cfg = daemon_cfg.get(name, {}) if isinstance(daemon_cfg, dict) else {}
        if not isinstance(task_cfg, dict):
            task_cfg = {}
        try:
            interval = int(task_cfg.get("auto_interval_seconds", default_interval))
        except (TypeError, ValueError):
            interval = default_interval
        if interval < 0:
            interval = 0
        if 0 < interval < _MIN_INTERVAL_SECONDS:
            interval = _MIN_INTERVAL_SECONDS
        extras = {k: v for k, v in task_cfg.items() if k != "auto_interval_seconds"}
        tasks.append(TaskConfig(name=name, interval_seconds=interval, extras=extras))

    return (enabled, tasks)


# ---------------------------------------------------------------------------
# Task runners — each takes (workspace, extras) and returns a summary
# ---------------------------------------------------------------------------


def _run_dream_cycle(workspace: str, extras: dict[str, Any]) -> dict[str, Any]:
    from .dream_cycle import run_dream_cycle

    dry_run = bool(extras.get("dry_run", False))
    auto_repair = bool(extras.get("auto_repair", False))
    report = run_dream_cycle(workspace, dry_run=dry_run, auto_repair=auto_repair)
    return {"ok": True, "dry_run": dry_run, "errors": len(getattr(report, "errors", []) or [])}


def _run_via_cron_runner(job_name: str, workspace: str, _extras: dict[str, Any]) -> dict[str, Any]:
    from .cron_runner import run_job

    return run_job(job_name, workspace)


#: The statuses of :func:`mind_mem.cron_runner.run_job` that report a failed job.
_FAILED_STATUSES = frozenset({"failed", "error", "timeout"})

_TASK_RUNNERS: dict[str, Callable[[str, dict[str, Any]], dict[str, Any]]] = {
    "dream_cycle": _run_dream_cycle,
    "intel_scan": lambda ws, extras: _run_via_cron_runner("intel_scan", ws, extras),
    "entity_ingest": lambda ws, extras: _run_via_cron_runner("entity_ingest", ws, extras),
    "transcript_scan": lambda ws, extras: _run_via_cron_runner("transcript_scan", ws, extras),
    # Opt-in on the cron side too (cron_runner.OPT_IN_JOB_DEFS). Here the
    # gate is the interval: `_run_loop` and the `--once` path only ever see
    # tasks whose interval_seconds > 0, so a default config never reaches
    # this runner at all.
    "session_summary": lambda ws, extras: _run_via_cron_runner("session_summary", ws, extras),
}


# ---------------------------------------------------------------------------
# Daemon
# ---------------------------------------------------------------------------


class Daemon:
    """Coordinates one background thread per enabled task.

    Each thread:
      1. Sleeps ``interval_seconds`` (in 1-second tick chunks so SIGINT
         is responsive).
      2. Calls the task runner.
      3. Logs success or failure but never propagates.
      4. Loops until ``stop()`` is called.

    Daemon takes no parameters that change per-call so it can be
    constructed once and started / stopped multiple times for tests.
    """

    def __init__(self, workspace: str, *, dry_run: bool = False) -> None:
        if not workspace:
            raise ValueError("workspace must be a non-empty path")
        self.workspace = workspace
        self.dry_run = dry_run
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []
        self._last_runs: dict[str, float] = {}
        self._lock = threading.Lock()

    # ----- lifecycle ---------------------------------------------------

    def start(self, tasks: list[TaskConfig]) -> int:
        """Spawn one thread per enabled task. Returns the count started."""
        enabled = [t for t in tasks if t.enabled]
        if not enabled:
            raise ValueError("no enabled tasks (every auto_interval_seconds is 0)")
        for task in enabled:
            t = threading.Thread(
                target=self._run_loop,
                args=(task,),
                name=f"mm-daemon-{task.name}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        return len(self._threads)

    def stop(self) -> None:
        """Signal every loop to exit. Threads are daemon=True so we don't join."""
        self._stop_event.set()

    def join(self, timeout: float | None = None) -> None:
        for t in self._threads:
            t.join(timeout=timeout)

    # ----- loop --------------------------------------------------------

    def _run_loop(self, task: TaskConfig) -> None:
        runner = _TASK_RUNNERS.get(task.name)
        if runner is None:
            _log.warning("daemon_unknown_task", extra={"task": task.name})
            return
        _log.info(
            "daemon_task_started",
            extra={"task": task.name, "interval_seconds": task.interval_seconds},
        )
        # First tick fires after the interval, not immediately, so a
        # bouncing daemon doesn't hammer the workspace at start.
        while not self._stop_event.is_set():
            for _ in range(task.interval_seconds):
                if self._stop_event.is_set():
                    return
                time.sleep(1)
            if self._stop_event.is_set():
                return
            self._tick(task, runner)

    def _tick(self, task: TaskConfig, runner: Callable[[str, dict[str, Any]], dict[str, Any]]) -> None:
        # Backpressure: if any producer in THIS process is behind, a
        # scheduled tick is the cheapest work to defer -- it is periodic
        # maintenance, and skipping one costs a single interval. The next
        # tick runs normally, so nothing is lost and `last_run` is
        # deliberately NOT stamped: a deferred tick must not read as a
        # completed one.
        #
        # `any_overloaded()` is False, silently, whenever v4.backpressure
        # is off, so an unconfigured daemon behaves exactly as before. It
        # is also False in a daemon process where no producer reports --
        # the guard fires when the daemon shares a process with a
        # reporting producer (an inbox watcher or the change stream), not
        # on the strength of some other machine's backlog.
        if _bp_any_overloaded():
            _log.warning("daemon_tick_deferred", extra={"task": task.name, "reason": "backpressure"})
            return
        if self.dry_run:
            _log.info("daemon_tick_dryrun", extra={"task": task.name})
            with self._lock:
                self._last_runs[task.name] = time.time()
            return
        try:
            summary = runner(self.workspace, task.extras)
            _log.info("daemon_tick_complete", extra={"task": task.name, "summary": summary})
        except Exception as exc:  # task failures must not kill the loop
            _log.error("daemon_tick_failed", extra={"task": task.name, "error": str(exc)})
        finally:
            with self._lock:
                self._last_runs[task.name] = time.time()

    # ----- introspection ----------------------------------------------

    def last_run(self, task_name: str) -> float | None:
        with self._lock:
            return self._last_runs.get(task_name)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_daemon(workspace: str, *, dry_run: bool = False, once: bool = False) -> int:
    """Block on the daemon until SIGINT / SIGTERM. Returns process exit code.

    ``once=True`` runs every enabled task one time and exits. Useful
    for test harnesses and one-shot operator runs.

    Exit codes: ``0`` every enabled task ran (or the daemon is disabled in
    config, which is a deliberate state, not a fault); ``1`` nothing ran —
    no task is enabled — or, under ``once``, at least one task failed: it
    raised, or its job reported ``failed``, ``error`` or ``timeout``. A
    failure under ``once`` must not exit 0: cron and CI read that as a
    clean maintenance run.
    """
    enabled, tasks = load_daemon_config(workspace)
    if not enabled:
        _log.warning("daemon_disabled", extra={"workspace": workspace})
        print("mind-mem daemon: disabled in config (set daemon.enabled = true)")
        return 0

    enabled_tasks = [t for t in tasks if t.enabled]
    if not enabled_tasks:
        print(
            "mind-mem daemon: no tasks enabled — set "
            "daemon.<task>.auto_interval_seconds (>= 60) for at least one of: "
            f"{', '.join(DEFAULT_INTERVALS.keys())}"
        )
        return 1

    start_reader(workspace)  # a store that cannot start raises here, before a task runs
    print(
        f"mind-mem daemon: starting {len(enabled_tasks)} task(s) — " + ", ".join(f"{t.name}({t.interval_seconds}s)" for t in enabled_tasks)
    )

    daemon = Daemon(workspace, dry_run=dry_run)

    if once:
        # Run each task synchronously, exactly once, then exit. Failures are
        # counted, not just printed: --once is what cron and CI call, and a
        # zero exit code there means "maintenance ran clean". Returning 0
        # after every task raised would record a successful run.
        failed: list[str] = []
        for task in enabled_tasks:
            runner = _TASK_RUNNERS.get(task.name)
            if runner is None:
                _log.warning("daemon_unknown_task_once", extra={"task": task.name})
                print(f"  [once] {task.name}: FAILED — no runner registered for this task")
                failed.append(task.name)
                continue
            try:
                summary = runner(workspace, task.extras)
                print(f"  [once] {task.name}: {summary}")
                if isinstance(summary, dict) and summary.get("status") in _FAILED_STATUSES:
                    failed.append(task.name)  # a job that reports its failure failed, though it raised nothing
            except StoreRefused:  # the refusal of the store is the answer of the command, not one failed task
                raise
            except Exception as exc:
                print(f"  [once] {task.name}: FAILED — {exc}")
                _log.error("daemon_once_failed", extra={"task": task.name, "error": str(exc)})
                failed.append(task.name)
        if failed:
            print(f"mind-mem daemon: {len(failed)} of {len(enabled_tasks)} task(s) failed — {', '.join(failed)}")
            return 1
        return 0

    daemon.start(enabled_tasks)

    # Translate SIGINT / SIGTERM into a clean stop.
    def _on_signal(signum: int, _frame: Any) -> None:
        print(f"\nmind-mem daemon: signal {signum} received, shutting down ...")
        daemon.stop()

    signal.signal(signal.SIGINT, _on_signal)
    try:
        signal.signal(signal.SIGTERM, _on_signal)
    except (AttributeError, ValueError):
        pass  # Windows / non-main-thread

    try:
        # Block until stop_event fires; join threads with a small grace.
        while not daemon._stop_event.is_set():
            time.sleep(1)
    except KeyboardInterrupt:
        daemon.stop()
    finally:
        daemon.join(timeout=5.0)

    return 0
