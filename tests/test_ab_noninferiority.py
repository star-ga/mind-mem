"""A "not worse" verdict for paired benchmarks (ROADMAP: paired benchmarks, 2026-11-23).

Each rule has a positive control: the fixture that must pass and the fixture
that must not, so a gate that always says yes or always says no goes red.
"""

from __future__ import annotations

import json
from fractions import Fraction

import pytest

from mind_mem.bench import ab_stats
from mind_mem.bench.ab_cli import main
from mind_mem.bench.ab_margins import MarginError, load_margins, margin_for
from mind_mem.bench.ab_report import ReportError, build_report
from mind_mem.bench.ab_stats import smallest_noninferior_discordant, summarise_noninferiority

DELTA = Fraction(3, 100)
ALPHA = Fraction(1, 20)


def pairs(memory_only: int, control_only: int, both: int = 0) -> list[tuple[bool, bool]]:
    return [(True, False)] * memory_only + [(False, True)] * control_only + [(True, True)] * both


def floor() -> int:
    return smallest_noninferior_discordant(DELTA, ALPHA)


def margins_file(tmp_path, text: str = '[repo_tasks]\ndelta = "3/100"\nreason = "three points"\n') -> str:
    path = tmp_path / "margins.toml"
    path.write_text(text, encoding="utf-8")
    return str(path)


class TestVerdict:
    def test_zero_losses_at_the_floor_is_non_inferior(self):
        result = summarise_noninferiority(pairs(floor(), 0), DELTA, ALPHA)
        assert result.verdict == "non_inferior"

    def test_below_the_floor_is_underpowered(self):
        result = summarise_noninferiority(pairs(floor() - 1, 0), DELTA, ALPHA)
        assert result.verdict == "underpowered"
        assert str(floor()) in result.note

    def test_clear_loss_is_inferiority_not_excluded(self):
        result = summarise_noninferiority(pairs(2, 30), DELTA, ALPHA)
        assert result.verdict == "inferiority_not_excluded"

    def test_no_discordant_pairs_is_underpowered(self):
        assert summarise_noninferiority(pairs(0, 0, both=9), DELTA, ALPHA).verdict == "underpowered"

    def test_a_two_sided_test_would_miss_the_floor_fixture(self):
        # Mutation guard: the one-sided test reaches the floor at exactly this size,
        # the two-sided McNemar p-value on the same split does not.
        assert ab_stats.mcnemar_exact(floor(), 0) > ALPHA
        assert summarise_noninferiority(pairs(floor(), 0), DELTA, ALPHA).verdict == "non_inferior"

    def test_a_larger_margin_lowers_the_floor(self):
        assert smallest_noninferior_discordant(Fraction(1, 5), ALPHA) < floor()

    def test_margin_outside_the_open_unit_interval_is_refused(self):
        for bad in (Fraction(0), Fraction(1), Fraction(-1, 10)):
            with pytest.raises(ValueError):
                summarise_noninferiority(pairs(5, 0), bad, ALPHA)

    def test_existing_two_sided_summary_is_unchanged(self):
        assert ab_stats.summarise(pairs(3, 1)).as_dict()["test"] == "mcnemar_exact_two_sided"


class TestMarginFile:
    def test_loads_exact_fraction_and_hash(self, tmp_path):
        loaded = load_margins(margins_file(tmp_path))
        assert margin_for(loaded, "repo_tasks").delta == Fraction(3, 100)
        assert len(loaded.sha256) == 64

    def test_missing_entry_refuses(self, tmp_path):
        with pytest.raises(MarginError, match="no margin entry"):
            margin_for(load_margins(margins_file(tmp_path)), "other")

    def test_entry_without_reason_refuses(self, tmp_path):
        with pytest.raises(MarginError, match="reason"):
            load_margins(margins_file(tmp_path, '[repo_tasks]\ndelta = "3/100"\n'))

    def test_float_delta_refuses(self, tmp_path):
        with pytest.raises(MarginError, match="fraction"):
            load_margins(margins_file(tmp_path, '[repo_tasks]\ndelta = 0.03\nreason = "x"\n'))

    def test_shipped_file_has_the_repo_task_entry(self):
        from pathlib import Path

        shipped = Path(__file__).resolve().parents[1] / "benchmarks" / "margins.toml"
        assert margin_for(load_margins(str(shipped)), "repo_tasks").delta > 0


def artifact(rows: list[tuple[bool, bool]], margins: dict | None = None) -> dict:
    results = [
        {
            "task_id": f"t{i}",
            "tier": "behavioral",
            "size_bucket": "small",
            "excluded": None,
            "outcome": {"memory_success": m, "control_success": c},
        }
        for i, (m, c) in enumerate(rows)
    ]
    payload = {
        "budget": {"steps": 1},
        "agent": {"name": "command"},
        "task_set": {"sha256": "abc", "selection": "all"},
        "counts": {"agent_inert_task_ids": []},
        "spend": {"control": {"prompt_tokens": 1}, "memory": {"prompt_tokens": 1}},
        "excluded": [],
        "results": results,
        "summary": {},
        "digest": "d" * 64,
    }
    if margins is not None:
        payload["margins"] = margins
    return payload


def write(tmp_path, payload: dict, name: str = "a.json") -> str:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


class TestReportWiring:
    def test_without_margins_the_report_has_no_new_key(self, tmp_path):
        path = write(tmp_path, artifact(pairs(floor(), 0)))
        assert "non_inferiority" not in build_report([path])

    def test_without_margins_the_report_is_unchanged(self, tmp_path):
        path = write(tmp_path, artifact(pairs(floor(), 0)))
        first = build_report([path])
        second = build_report([path], margins_path=None, benchmark=None)
        assert first == second

    def test_with_margins_the_row_sits_next_to_the_two_sided_row(self, tmp_path):
        loaded = load_margins(margins_file(tmp_path))
        path = write(tmp_path, artifact(pairs(floor(), 0), {"benchmark": "repo_tasks", "sha256": loaded.sha256}))
        report = build_report([path], margins_path=margins_file(tmp_path), benchmark="repo_tasks")
        assert report["summary"]["verdict"] in {"memory_better", "underpowered", "not_significant"}
        assert report["non_inferiority"]["verdict"] == "non_inferior"
        assert report["non_inferiority"]["margins_sha256"] == loaded.sha256

    def test_margin_file_edited_after_the_run_is_caught(self, tmp_path):
        mpath = margins_file(tmp_path)
        recorded = load_margins(mpath).sha256
        path = write(tmp_path, artifact(pairs(floor(), 0), {"benchmark": "repo_tasks", "sha256": recorded}))
        margins_file(tmp_path, '[repo_tasks]\ndelta = "50/100"\nreason = "loosened after the run"\n')
        with pytest.raises(ReportError, match="margin file changed"):
            build_report([path], margins_path=mpath, benchmark="repo_tasks")

    def test_benchmark_swapped_after_the_run_is_caught(self, tmp_path):
        # The same file holds a strict and a loose entry; the hash alone would let
        # a run recorded under the strict one be reported under the loose one.
        text = '[repo_tasks]\ndelta = "3/100"\nreason = "strict"\n[loose]\ndelta = "50/100"\nreason = "loose"\n'
        mpath = margins_file(tmp_path, text)
        recorded = load_margins(mpath).sha256
        path = write(tmp_path, artifact(pairs(floor(), 0), {"benchmark": "repo_tasks", "sha256": recorded}))
        assert build_report([path], margins_path=mpath, benchmark="repo_tasks")["non_inferiority"]["benchmark"] == "repo_tasks"
        with pytest.raises(ReportError, match="margin file changed"):
            build_report([path], margins_path=mpath, benchmark="loose")

    def test_artifact_that_never_read_the_margins_is_refused(self, tmp_path):
        path = write(tmp_path, artifact(pairs(floor(), 0)))
        with pytest.raises(ReportError, match="did not record"):
            build_report([path], margins_path=margins_file(tmp_path), benchmark="repo_tasks")

    def test_no_entry_for_the_benchmark_refuses(self, tmp_path):
        path = write(tmp_path, artifact(pairs(floor(), 0)))
        with pytest.raises(MarginError):
            build_report([path], margins_path=margins_file(tmp_path), benchmark="unlisted")

    def test_cli_report_prints_the_row(self, tmp_path, capsys):
        mpath = margins_file(tmp_path)
        recorded = load_margins(mpath).sha256
        path = write(tmp_path, artifact(pairs(floor(), 0), {"benchmark": "repo_tasks", "sha256": recorded}))
        code = main(["report", "--artifact", path, "--margins", mpath, "--benchmark", "repo_tasks"])
        assert code == 0
        assert "memory_ab_pooled_noninferiority_verdict: non_inferior" in capsys.readouterr().out

    def test_cli_report_without_margins_prints_no_row(self, tmp_path, capsys):
        path = write(tmp_path, artifact(pairs(floor(), 0)))
        assert main(["report", "--artifact", path]) == 0
        assert "noninferiority" not in capsys.readouterr().out


class TestRunReadsMarginsFirst:
    def test_frozen_margins_records_the_hash(self, tmp_path):
        import argparse

        from mind_mem.bench.ab_cli import _frozen_margins

        mpath = margins_file(tmp_path)
        got = _frozen_margins(argparse.Namespace(margins=mpath, benchmark="repo_tasks"))
        assert got == {"benchmark": "repo_tasks", "sha256": load_margins(mpath).sha256}

    def test_run_refuses_a_benchmark_without_an_entry(self, tmp_path):
        import argparse

        from mind_mem.bench.ab_cli import _frozen_margins

        with pytest.raises(SystemExit, match="no margin entry"):
            _frozen_margins(argparse.Namespace(margins=margins_file(tmp_path), benchmark="unlisted"))

    def test_run_door_writes_the_margin_hash_into_the_run_meta(self, tmp_path, monkeypatch):
        # Enters through the served door: ``run --margins ... --benchmark ...`` parsed by main().
        from mind_mem.bench import ab_cli

        seen: dict = {}

        def fake_run_suite(repo, tasks, agent, workdir, budget, python, meta, passthrough):
            seen.update(meta)
            return {"meta": dict(meta)}

        monkeypatch.setattr(ab_cli, "_load", lambda args: (str(tmp_path / "ts.json"), ()))
        (tmp_path / "ts.json").write_text("{}", encoding="utf-8")
        monkeypatch.setattr(ab_cli, "get_agent", lambda *a, **k: object())
        monkeypatch.setattr(ab_cli, "run_suite", fake_run_suite)
        monkeypatch.setattr(ab_cli, "_write", lambda payload, out, repo: out)
        monkeypatch.setattr(ab_cli, "_print_scorecard", lambda payload, out: None)
        mpath = margins_file(tmp_path)
        argv = ["run", "--repo", str(tmp_path), "--workdir", str(tmp_path / "w"), "--out", "o.json"]
        assert main([*argv, "--margins", mpath, "--benchmark", "repo_tasks"]) == 0
        assert seen["margins"] == {"benchmark": "repo_tasks", "sha256": load_margins(mpath).sha256}
        seen.clear()
        assert main(argv) == 0
        assert "margins" not in seen

    def test_run_door_refuses_margins_without_a_benchmark(self, tmp_path, monkeypatch):
        from mind_mem.bench import ab_cli

        monkeypatch.setattr(ab_cli, "_load", lambda args: (str(tmp_path / "ts.json"), ()))
        monkeypatch.setattr(ab_cli, "get_agent", lambda *a, **k: object())
        (tmp_path / "ts.json").write_text("{}", encoding="utf-8")
        with pytest.raises(SystemExit, match="go together"):
            main(["run", "--repo", str(tmp_path), "--margins", margins_file(tmp_path)])
