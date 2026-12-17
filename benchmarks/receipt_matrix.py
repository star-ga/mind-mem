# Copyright 2026 STARGA, Inc.
"""RE.4 receipt matrix: the measurements the local pilot left open.

Arms, all on one machine, one corpus, one query set and one scoring instant:

* ``recall``: ordinary recall (ledger off) against existing recording (ledger on).
* ``modes``: V1, V2 attested, V2 anticipation and repeated-answer rows; append
  latency per mode, then export and verify of the mixed ledger.
* ``live_append``: receipt and occurrence exports while a writer appends.
* ``cold``: fresh-process export after asking the kernel to drop the ledger's
  cached pages (``posix_fadvise`` DONTNEED; requested, not guaranteed).
* ``long``: export, verify and occurrence export over long synthetic histories,
  including one past the 8 MiB snapshot limit, which must refuse explicitly.
* ``write_amp``: logical bytes per recorded event and physical bytes written
  (Linux ``/proc/self/io``) with the ledger on minus off.
* ``memory``: peak RSS of a fresh process that exports and verifies.

Budgets are fixed in ``receipt_matrix_budgets.json`` before any scored run;
``check`` applies them and exits non-zero on any miss. Usage::

    python3 benchmarks/receipt_matrix.py run --out receipt-matrix.json
    python3 benchmarks/receipt_matrix.py check --results receipt-matrix.json

``--quick`` shrinks every arm for the fixture gate. No query text or block
content is written to the results; only counts, sizes, timings and statuses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from receipt_matrix_check import BUDGETS, _pct, check  # noqa: E402

from mind_mem import __version__  # noqa: E402
from mind_mem.recall import recall  # noqa: E402
from mind_mem.recall_digests import served_set_digest  # noqa: E402
from mind_mem.receipt_identity import provision  # noqa: E402
from mind_mem.receipt_occurrences import export_occurrences, verify_occurrences  # noqa: E402
from mind_mem.retrieval_receipts import ReceiptError, export_receipt, verify_receipt  # noqa: E402
from mind_mem.served_ledger import (  # noqa: E402
    GENESIS_ROW_HASH,
    HEAD_RELPATH,
    ServedRun,
    append_served_run,
    ledger_path,
    row_hash,
    run_id,
)

SCHEMA = "mind-mem/receipt-matrix-results/1"
_TEXT: dict[str, Any] = {"capture_output": True, "text": True, "encoding": "utf-8"}
_WORDS = "alpha beta gamma delta ledger cache index vector schema budget release audit query block graph tier".split()
SIZES = {"full": (1000, 5000, 10000, 14000, 20000), "quick": (50, 400, 16000)}  # 16000+ rows pass 8 MiB


def _timed(fn: Callable[[], Any]) -> tuple[float, float, Any]:
    wall, cpu = time.perf_counter(), time.process_time()
    out = fn()
    return time.perf_counter() - wall, time.process_time() - cpu, out


def _workspace(root: Path, *, blocks: int, ledger: bool) -> Path:
    """A synthetic decisions corpus, deterministic in *blocks*."""
    root.mkdir(parents=True)
    (root / "decisions").mkdir()
    (root / ".mind-mem-ledger").mkdir()
    lines = []
    for i in range(blocks):
        words = " ".join(_WORDS[(i * k) % len(_WORDS)] for k in (1, 3, 5, 7))
        lines.append(f"[D-20261217-{i:04d}]\nStatement: Decide {words} {i}\nStatus: active\nDate: 2026-12-17\nTags: {_WORDS[i % 16]}\n")
    (root / "decisions" / "DECISIONS.md").write_text("\n---\n\n".join(lines), encoding="utf-8")
    (root / "mind-mem.json").write_text(json.dumps({"served_ledger": {"enabled": ledger}}), encoding="utf-8")
    return root


def _queries(n: int) -> list[str]:
    return [f"{_WORDS[i % 16]} {_WORDS[(i * 5 + 3) % 16]}" for i in range(n)]


def _ledger_bytes(ws: Path) -> int:
    return sum(p.stat().st_size for p in (Path(ledger_path(ws)), ws / HEAD_RELPATH) if p.exists())


def arm_recall(tmp: Path, *, blocks: int, queries: list[str], repeats: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, enabled in (("ordinary", False), ("recording", True)):
        ws = _workspace(tmp / f"recall-{name}", blocks=blocks, ledger=enabled)
        for q in queries[:3]:
            recall(str(ws), q, limit=10)  # warm-up, not scored
        before, walls, cpus, errors = _ledger_bytes(ws), [], [], 0
        for _ in range(repeats):
            for q in queries:
                try:
                    wall, cpu, _res = _timed(lambda q=q: recall(str(ws), q, limit=10))
                except Exception:  # noqa: BLE001 - counted, never hidden
                    errors += 1
                    continue
                walls.append(wall)
                cpus.append(cpu)
        events = len(walls)
        out[name] = {
            "latency_s": _pct(walls),
            "cpu_s": _pct(cpus),
            "throughput_per_s": events / sum(walls) if walls else 0.0,
            "errors": errors,
            "ledger_bytes_per_event": (_ledger_bytes(ws) - before) / events if events else 0.0,
        }
    out["overhead_p95_s"] = out["recording"]["latency_s"].get("p95", 0) - out["ordinary"]["latency_s"].get("p95", 0)
    return out


def _append(ws: Path, i: int, mode: str) -> None:
    ids = ("D-REPEAT",) if mode == "repeated" else (f"D-{mode}-{i:05d}",)
    kwargs: dict[str, Any] = {}
    if mode in ("v2_attested", "v2_anticipation"):
        kwargs = {"serve_kind": mode[3:], "context_digest": "4" * 64}
    append_served_run(
        ws,
        query_hash="1" * 64,
        served_digest=served_set_digest(ids),
        ids=ids,
        pipeline_hash="2" * 64,
        index_anchor="3" * 64,
        scoring_instant="2026-12-17",
        **kwargs,
    )


def arm_modes(tmp: Path, *, per_mode: int) -> dict[str, Any]:
    ws = _workspace(tmp / "modes", blocks=1, ledger=True)
    out: dict[str, Any] = {}
    for mode in ("v1", "v2_attested", "v2_anticipation", "repeated"):
        walls = [_timed(lambda i=i: _append(ws, i, mode))[0] for i in range(per_mode)]
        out[mode] = {"append_latency_s": _pct(walls)}
    wall_e, _, package = _timed(lambda: export_receipt(ws))
    wall_v, _, report = _timed(lambda: verify_receipt(package))
    out["mixed"] = {"export_s": wall_e, "verify_s": wall_v, "status": report["status"], "rows": report.get("rows_checked")}
    return out


def arm_live_append(tmp: Path, *, exports: int) -> dict[str, Any]:
    ws = _workspace(tmp / "live", blocks=1, ledger=True)
    _append(ws, 0, "v1")
    provision(ws)
    _append(ws, 1, "v1")
    stop, appended = threading.Event(), [0]

    def writer() -> None:
        while not stop.is_set():
            _append(ws, 2 + appended[0], "v1")
            appended[0] += 1

    thread = threading.Thread(target=writer, daemon=True)
    start = time.perf_counter()
    thread.start()
    walls, statuses = [], []
    try:
        for _ in range(exports):
            wall, _, raw = _timed(lambda: export_occurrences(ws))
            walls.append(wall)
            statuses.append(verify_occurrences(raw)["status"])
    finally:
        stop.set()
        thread.join()
    elapsed = time.perf_counter() - start
    inconsistent = sum(1 for s in statuses if s != "locally_consistent")
    return {"export_s": _pct(walls), "inconsistent_exports": inconsistent, "appends_per_s": appended[0] / elapsed}


_CHILD = """
import json, os, resource, sys, time
sys.path.insert(0, sys.argv[2])
from mind_mem.retrieval_receipts import export_receipt, verify_receipt
ws, cold = sys.argv[1], sys.argv[3] == "cold"
if cold and hasattr(os, "posix_fadvise"):
    for rel in (".mind-mem-ledger/served.jsonl", ".mind-mem-ledger/served.head"):
        fd = os.open(os.path.join(ws, rel), os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
t = time.perf_counter(); pkg = export_receipt(ws); e = time.perf_counter() - t
t = time.perf_counter(); st = verify_receipt(pkg)["status"]; v = time.perf_counter() - t
print(json.dumps({"export_s": e, "verify_s": v, "status": st, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
"""


def _child(ws: Path, mode: str) -> dict[str, Any]:
    done = subprocess.run([sys.executable, "-c", _CHILD, str(ws), str(ROOT / "src"), mode], **_TEXT, check=True)
    return json.loads(done.stdout.strip().splitlines()[-1])


def _synthetic_ledger(ws: Path, rows: int) -> None:
    """Write a valid V1 chain of *rows* rows in one pass (no per-row fsync), then its head."""
    prev, lines = GENESIS_ROW_HASH, []
    for seq in range(rows):
        ids = (f"D-LONG-{seq:06d}",)
        digest = served_set_digest(ids)
        rid = run_id(query_hash="1" * 64, served_digest=digest, pipeline_hash="2" * 64)
        row = ServedRun(seq, prev, rid, "1" * 64, digest, ids, "2" * 64, "3" * 64, "2026-12-17")
        lines.append(json.dumps(row.to_row(), sort_keys=True, separators=(",", ":")))
        prev = row_hash(row)
    Path(ledger_path(ws)).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ws / HEAD_RELPATH).write_text(prev + "\n", encoding="utf-8")


def arm_long_and_cold(tmp: Path, *, sizes: tuple[int, ...], samples: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for rows in sizes:
        ws = _workspace(tmp / f"long-{rows}", blocks=1, ledger=True)
        _synthetic_ledger(ws, rows)
        entry: dict[str, Any] = {"ledger_bytes": Path(ledger_path(ws)).stat().st_size}
        try:
            walls = [_timed(lambda: export_receipt(ws))[0] for _ in range(samples)]
        except ReceiptError as exc:
            entry.update(outcome="refused_over_limit" if "limit" in str(exc) else "error", reason=str(exc)[:160])
            out[str(rows)] = entry
            continue
        package = export_receipt(ws)
        entry.update(outcome="exported", export_s=_pct(walls), package_bytes=len(package))
        entry["verify_s"] = _pct([_timed(lambda: verify_receipt(package))[0] for _ in range(samples)])
        entry["status"] = verify_receipt(package)["status"]
        _append(ws, 0, "v1")  # an occurrence after provisioning needs one recorded row
        provision(ws)
        _append(ws, 1, "v1")
        occ = export_occurrences(ws)
        entry["occurrence_package_bytes"] = len(occ)
        entry["occurrence_verify_status"] = verify_occurrences(occ)["status"]
        entry["warm_process"] = [_child(ws, "warm") for _ in range(samples)]
        entry["cold_process"] = [_child(ws, "cold") for _ in range(samples)]
        out[str(rows)] = entry
    return out


def _io_write_bytes() -> int | None:
    try:
        for line in Path("/proc/self/io").read_text(encoding="utf-8").splitlines():
            if line.startswith("write_bytes:"):
                return int(line.split()[1])
    except OSError:
        return None
    return None


def arm_write_amp(tmp: Path, *, blocks: int, queries: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, enabled in (("off", False), ("on", True)):
        ws = _workspace(tmp / f"amp-{name}", blocks=blocks, ledger=enabled)
        recall(str(ws), queries[0], limit=10)
        os.sync()
        before_io, before_bytes = _io_write_bytes(), _ledger_bytes(ws)
        for q in queries:
            recall(str(ws), q, limit=10)
        os.sync()
        after_io = _io_write_bytes()
        physical = None if before_io is None or after_io is None else (after_io - before_io) / len(queries)
        out[name] = {"physical_bytes_per_event": physical, "logical_bytes_per_event": (_ledger_bytes(ws) - before_bytes) / len(queries)}
    on, off = out["on"], out["off"]
    if on["physical_bytes_per_event"] is None or off["physical_bytes_per_event"] is None:
        out["ledger_physical_bytes_per_event"] = None
        out["note"] = "physical bytes unavailable (no /proc/self/io)"
    else:
        out["ledger_physical_bytes_per_event"] = on["physical_bytes_per_event"] - off["physical_bytes_per_event"]
        logical = on["logical_bytes_per_event"] or 1.0
        out["write_amplification"] = out["ledger_physical_bytes_per_event"] / logical
    return out


def _environment() -> dict[str, Any]:
    try:
        rev = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], **_TEXT, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], **_TEXT).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        rev, dirty = "unknown", True
    names = [ln.split(":", 1)[1].strip() for ln in _read("/proc/cpuinfo").splitlines() if ln.startswith("model name")]
    cpu = names[0] if names else platform.processor()
    return {
        "source_revision": rev,
        "source_dirty": dirty,
        "mind_mem_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "budgets_sha256": hashlib.sha256(BUDGETS.read_bytes()).hexdigest(),
    }


def _read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError:
        return ""


def run(out: Path, *, quick: bool) -> dict[str, Any]:
    blocks, nq, repeats = (40, 8, 2) if quick else (2000, 100, 5)
    queries = _queries(nq)
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with tempfile.TemporaryDirectory(prefix="mm-receipt-matrix-") as tmp_name:
        tmp = Path(tmp_name)
        results: dict[str, Any] = {
            "schema": SCHEMA,
            "profile": "quick" if quick else "full",
            "started_utc": started,
            "environment": _environment(),
            "recall": arm_recall(tmp, blocks=blocks, queries=queries, repeats=repeats),
            "modes": arm_modes(tmp, per_mode=10 if quick else 200),
            "live_append": arm_live_append(tmp, exports=3 if quick else 20),
            "long": arm_long_and_cold(tmp, sizes=SIZES["quick" if quick else "full"], samples=2 if quick else 10),
            "write_amp": arm_write_amp(tmp, blocks=blocks, queries=queries),
        }
    results["peak_rss_mib_this_process"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    results["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if out.exists():
        raise SystemExit(f"refusing to replace {out}")
    out.write_text(json.dumps(results, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--out", required=True, type=Path)
    p_run.add_argument("--quick", action="store_true")
    p_check = sub.add_parser("check")
    p_check.add_argument("--results", required=True, type=Path)
    p_check.add_argument("--budgets", type=Path, default=BUDGETS)
    args = parser.parse_args(argv)
    if args.cmd == "run":
        run(args.out, quick=args.quick)
        print(f"wrote {args.out}")
        return 0
    results = json.loads(args.results.read_text(encoding="utf-8"))
    misses = check(results, json.loads(args.budgets.read_text(encoding="utf-8")))
    print(json.dumps({"budgets_passed": not misses, "misses": misses}, indent=1))
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main())
