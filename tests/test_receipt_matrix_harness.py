"""RE.4: the receipt matrix harness runs end to end and its budgets bite.

The quick profile is the fixture gate. Real numbers come only from the full
profile on the measurement host; nothing here asserts a measured figure.
"""

from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "benchmarks" / "receipt_matrix.py"
CHECKER = ROOT / "benchmarks" / "receipt_matrix_check.py"
BUDGETS = ROOT / "benchmarks" / "receipt_matrix_budgets.json"
sys.path.insert(0, str(ROOT / "benchmarks"))


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(HARNESS), *args], capture_output=True, text=True, encoding="utf-8", timeout=600, cwd=ROOT)


@pytest.fixture(scope="module")
def quick(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("matrix") / "results.json"
    done = _cli("run", "--quick", "--out", str(out))
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(out.read_text(encoding="utf-8"))


def _check(results: dict) -> list[str]:
    from receipt_matrix_check import check

    return check(results, json.loads(BUDGETS.read_text(encoding="utf-8")))


def test_every_arm_reports(quick: dict) -> None:
    assert quick["schema"] == "mind-mem/receipt-matrix-results/1"
    assert quick["profile"] == "quick"
    for arm in ("recall", "modes", "live_append", "long", "write_amp", "environment"):
        assert arm in quick, arm
    assert set(quick["modes"]) == {"v1", "v2_attested", "v2_anticipation", "repeated", "mixed"}
    for name in ("ordinary", "recording"):
        assert {"p50", "p95", "p99"} <= set(quick["recall"][name]["latency_s"])
        assert quick["recall"][name]["errors"] == 0
    assert quick["recall"]["ordinary"]["ledger_bytes_per_event"] == 0
    assert quick["recall"]["recording"]["ledger_bytes_per_event"] > 0


def test_the_environment_names_the_source_and_the_budgets(quick: dict) -> None:
    env = quick["environment"]
    for key in ("source_revision", "mind_mem_version", "python", "platform", "cpu", "budgets_sha256"):
        assert env[key], key


def test_live_exports_all_verify(quick: dict) -> None:
    assert quick["live_append"]["inconsistent_exports"] == 0
    assert quick["live_append"]["export_s"]["n"] >= 3


def test_a_history_past_the_snapshot_limit_refuses_and_never_truncates(quick: dict) -> None:
    refused = [e for e in quick["long"].values() if e["outcome"] == "refused_over_limit"]
    assert refused, "the quick profile must include one history past the snapshot limit"
    assert all(e["ledger_bytes"] > 8 * 1024 * 1024 for e in refused)
    exported = [e for e in quick["long"].values() if e["outcome"] == "exported"]
    assert exported and all(e["status"] == "locally_consistent" for e in exported)
    assert all(e["cold_process"] and e["warm_process"] for e in exported)


def test_the_quick_fixture_passes_every_budget(quick: dict) -> None:
    assert _check(quick) == []


def test_no_query_text_reaches_the_results(quick: dict) -> None:
    from receipt_matrix import _queries

    text = json.dumps(quick)
    for query in _queries(8):
        assert query not in text


def test_every_budget_the_check_reads_is_declared() -> None:
    used = set(re.findall(r'b\["([a-z0-9_]+)"\]', CHECKER.read_text(encoding="utf-8")))
    declared = set(json.loads(BUDGETS.read_text(encoding="utf-8"))["budgets"])
    assert used and used == declared


@pytest.mark.parametrize(
    "plant",
    [
        lambda r: r["live_append"].__setitem__("inconsistent_exports", 1),
        lambda r: r["recall"].__setitem__("overhead_p95_s", 10.0),
        lambda r: r["recall"]["recording"].__setitem__("ledger_bytes_per_event", 0),
        lambda r: r["modes"]["mixed"].__setitem__("status", "inconsistent"),
        lambda r: r["write_amp"].__setitem__("ledger_physical_bytes_per_event", 10**7),
        lambda r: next(e for e in r["long"].values() if e["outcome"] == "exported").__setitem__("package_bytes", 10**9),
        lambda r: next(e for e in r["long"].values() if e["outcome"] == "exported")["cold_process"][0].__setitem__("peak_rss_kib", 10**7),
        lambda r: next(e for e in r["long"].values() if e["outcome"] == "refused_over_limit").update(
            outcome="exported", status="locally_consistent"
        ),
    ],
    ids=["live", "overhead", "nothing-recorded", "mixed", "write-amp", "package", "rss", "silent-truncation"],
)
def test_a_planted_miss_fails_the_check(quick: dict, plant) -> None:
    broken = copy.deepcopy(quick)
    plant(broken)
    assert _check(broken), "a planted budget miss must fail the check"


def test_check_cli_exits_non_zero_on_a_miss(quick: dict, tmp_path: Path) -> None:
    broken = copy.deepcopy(quick)
    broken["live_append"]["inconsistent_exports"] = 2
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    done = _cli("check", "--results", str(path))
    assert done.returncode == 1
    assert json.loads(done.stdout)["budgets_passed"] is False


def test_run_refuses_to_replace_existing_results(tmp_path: Path) -> None:
    out = tmp_path / "results.json"
    out.write_text("{}", encoding="utf-8")
    done = _cli("run", "--quick", "--out", str(out))
    assert done.returncode != 0
    assert out.read_text(encoding="utf-8") == "{}"


def test_the_live_arm_verifies_every_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import receipt_matrix

    monkeypatch.setattr(receipt_matrix, "verify_occurrences", lambda raw: {"status": "inconsistent"})
    out = receipt_matrix.arm_live_append(tmp_path, exports=2)
    assert out["inconsistent_exports"] == 2
