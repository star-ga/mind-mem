# Copyright 2026 STARGA, Inc.
"""Public-text gates G-1 to G-8 and G-12: one positive and one negative control per rule.

Every fixture string is synthetic and is built from parts, so this file holds
no phrase that the gates themselves reject. Deleting one rule from
``scripts/public_text_rules.py`` turns exactly its positive controls red, and
the negative controls prove that product documentation is not a finding.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"


def _load(name: str) -> ModuleType:
    sys.path.insert(0, str(SCRIPTS))  # shortcut: the gate modules import each other by bare name
    spec = importlib.util.spec_from_file_location(f"_t_{name}", SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rules = _load("public_text_rules")
gates = _load("public_text_gates")

Q = "BACK" + "LOG"
ROAD = "ROADMAP.md"
DOCS = "docs/guide.md"

#: ``(rule id, path, fixture)``. Each fixture must raise exactly its rule.
POSITIVE: tuple[tuple[str, str, str], ...] = (
    ("queue-code", ROAD, f"Queued as {Q} / NOT_" + "RUN, documentation only."),
    ("queue-status-line", ROAD, "Status: Proposed; NOT_" + "RUN pending."),
    ("citation-arxiv-id", DOCS, "See arXiv:" + "9913." + "01234 for the method."),
    ("citation-arxiv-id-old", DOCS, "See arXiv:hep-th/" + "9913" + "001."),
    ("citation-arxiv-url", DOCS, "See https://arxiv" + ".org/abs/9913." + "01234"),
    ("citation-doi", DOCS, "The method (doi:10." + "99999/ctrl.1) reports a gain."),
    ("citation-repo-url", DOCS, "Code at github" + ".com/some-org/some-repo"),
    ("citation-author-credit", DOCS, "Following Smith et " + "al. the decay is exponential."),
    ("attribution-phrase", DOCS, "Insp" + "ired by Zebra, we added a decay term."),
    ("attribution-worth", DOCS, "A distinction worth " + "borrowing."),
    ("provenance-sentence", DOCS, "Provenance lives in " + "governed memory, not here."),
    ("prior-art-heading", DOCS, "## Prior " + "art for decay"),
    ("source-by-role", DOCS, "It follows the ex" + "ternal tutorial closely."),
    ("process-word", DOCS, "This la" + "ne finished the audit."),
    ("process-word", DOCS, "The audit se" + "at ruled on it."),
    ("status-token-line", DOCS, "BLOCK" + "ED"),
    ("machine-path-home", DOCS, "cd /home/" + "jdoe/work"),
    ("machine-path-root", DOCS, "cd /ro" + "ot/" + "proj"),
    ("machine-path-users", DOCS, "cd /Users/" + "jdoe/work"),
    ("machine-path-data", DOCS, "cp x /data/" + "checkpoints/x"),
    ("machine-path-tmp", ROAD, "The run writes /tmp/" + "work.json first."),
    ("machine-rental", ROAD, "The run needs a rented " + "GPU machine."),
    ("machine-rental", ROAD, "The run costs $2" + "/hr."),
    ("helper-audited-by", DOCS, "Audited by Cl" + "aude, 2026."),
    ("helper-n-llm", DOCS, "A 4-L" + "LM consensus agreed."),
    ("helper-generated-with", DOCS, "Generated wi" + "th [Claude Code]"),
    ("helper-co-author", DOCS, "Co-Authored-" + "By: X <x@example.com>"),
)

#: ``(path, line)``. Product documentation and synthetic fixtures: no rule may fire.
NEGATIVE: tuple[tuple[str, str], ...] = (
    (ROAD, "Status: Proposed; implementation and validation pending. Existing technical and release requirements remain in force."),
    (ROAD, "Acceptance: record unsupported/NOT_" + "RUN explicitly."),
    (DOCS, "See arXiv:2501.00001 and https://arxiv" + ".org/abs/2501.00002v2 and doi:10.0000/example.1."),
    (DOCS, "arXiv:hep-th/0000001 is a synthetic old-style id."),
    (DOCS, "Code at github" + ".com/example-org/example-repo and github" + ".com/star-ga/mind-mem."),
    (DOCS, "See https://docs.github" + ".com/rest for the REST API."),
    (DOCS, "Following Sample et " + "al. the decay is exponential; tests/test_x.py et al. import it."),
    (DOCS, "Insp" + "ired by recent research on memory decay."),
    (DOCS, "Insp" + "ired by SomeProduct, we added a decay term."),
    (DOCS, "Provenance lives natively in mind-mem v4: source SHA256, typed edges."),
    (DOCS, "## Decay policy"),
    (DOCS, "Recent window as its own lane (opt-in A/B arm); tenant, lane and session scope; seat 12C."),
    (DOCS, "A research paper from the lab is cited by name elsewhere."),
    (DOCS, "BLOCK" + "ED by the guard"),
    (DOCS, "cd /home/user/work; ls /home/you/mem; /Users/you/x; ollama-models:/ro" + "ot/.ollama"),
    (DOCS, 'member.startswith(f"{wheel_data}/data/")'),
    (DOCS, "mm inject > /tmp/" + "ctx.md"),  # product usage text is not a roadmap
    (ROAD, "The run needs a GPU with 24 GB of memory."),
    (ROAD, "A subscription id is stored; operator approval of a proposal is a product feature."),
    (DOCS, "Reviewed by Alice; the LLM judge scores it; the file is regenerated without an override."),
    (DOCS, "Co-authorship is not implied."),
)


def _ids(path: str, line: str) -> list[str]:
    return sorted({r[1] for r in rules.scan_lines(path, [line])})


@pytest.mark.parametrize(("rule_id", "path", "line"), POSITIVE, ids=[f"{r}-{i}" for i, (r, _, _) in enumerate(POSITIVE)])
def test_positive_control_fires_exactly_its_rule(rule_id: str, path: str, line: str) -> None:
    assert _ids(path, line) == [rule_id], line


@pytest.mark.parametrize(("path", "line"), NEGATIVE, ids=[f"neg-{i}" for i in range(len(NEGATIVE))])
def test_negative_control_is_clean(path: str, line: str) -> None:
    assert _ids(path, line) == [], line


def test_every_rule_has_a_positive_control() -> None:
    assert {r.rule_id for r in rules.RULES} == {r for r, _, _ in POSITIVE}


def test_the_rule_files_do_not_match_their_own_rules() -> None:
    for name in ("public_text_rules.py", "public_text_gates.py", "public_text_allow.py"):
        text = (SCRIPTS / name).read_text(encoding="utf-8")
        assert [r for r in rules.scan_lines(f"scripts/{name}", text.splitlines()) if r[1] != "citation-repo-url"] == [], name


def test_new_modules_stay_small() -> None:
    for name in ("public_text_rules.py", "public_text_gates.py", "public_text_allow.py"):
        assert len((SCRIPTS / name).read_text(encoding="utf-8").splitlines()) <= 400, name


# -- G-1 status form ---------------------------------------------------------

_OK = "Status: Proposed; implementation and validation pending. Existing technical and release requirements remain in force."


def _status(text: str) -> list[str]:
    return sorted(r[2] for r in gates.status_findings(ROAD, text.splitlines()))


def test_a_new_entry_needs_the_house_status() -> None:
    assert _status("## Item (2026-12-02)\nbody\n") == ["status-missing"]
    assert _status("## Item (2026-12-02)\nStatus: planned.\n") == ["status-form"]
    assert _status(f"## Item (2026-12-02)\n{_OK}\n") == []
    assert _status("## Item (2026-12-02, Proposed)\nStatus: Implemented, measured 2026-12-02.\n") == []


def test_an_old_entry_keeps_its_own_status_form() -> None:
    assert _status("## Item (2026-11-01)\nStatus: planned.\n\n## Other (2026-08-01)\nno status\n") == []


# -- G-2 private names -------------------------------------------------------


def test_a_name_matches_with_any_separator_between_its_parts() -> None:
    pat = gates.deny_patterns(["Zebrafish Lab"])[0][1]
    for hit in (
        "zebrafish-lab",
        "ZebrafishLab",
        "zebrafish_lab",
        "the Zebrafish Lab team",
        "Zebrafish.Lab",
        "Zebrafish/Lab",
        "ZEBRAFISH LAB",
    ):
        assert pat.search(hit), hit
    for miss in ("zebrafish labs", "azebrafishlab", "zebrafish and lab", "zebrafish--lab"):
        assert not pat.search(miss), miss


def test_a_name_matches_as_dash_form_space_form_dot_form_mixed_form_and_in_a_dated_path() -> None:
    pat = gates.deny_patterns(["zebra-lab"])[0][1]
    for hit in (
        "zebra-lab",
        "ZebraLab",
        "zebra_lab",
        "see star-org/zebra-lab here",
        "zebra-lab/main",
        "zebra lab notes",
        "zebra.lab",
        "zebra/lab.mind",
        "zebra-lab/2026-11-30/file",
        "zebra lab/2026-11-30/file",
        "x/zebra.lab/2026/file.md",
        "zebra-lab/1.5",
    ):
        assert pat.search(hit), hit
    triple = gates.deny_patterns(["zebra-lab-pro"])[0][1]
    assert triple.search("zebra_lab_pro") and triple.search("zebralab_pro")


def test_only_the_format_tag_and_a_tracked_path_are_exempt() -> None:
    pat = gates.deny_patterns(["zebra-lab"])[0][1]
    for tag in ("zebra-lab/1", "ZEBRA-LAB/2 tag", "(zebra-lab/12)", "uses zebra_lab/3."):
        assert not pat.search(tag), tag
    tracked = frozenset({"docs/zebra-lab-notes.md", "zebra/lab.mind"})
    deny = gates.deny_patterns(["zebra-lab"])
    rows = lambda text: gates.scan_text(DOCS, text, tracked, deny)  # noqa: E731
    assert [r[2] for r in rows("see zebra/lab.mind for it")] == []
    assert [r[2] for r in rows("see `docs/zebra-lab-notes.md` for it")] == []
    assert [r[2] for r in rows("see docs/zebra-lab-other.md for it")] == ["private-name"]
    assert [r[2] for r in rows("see zebra-lab/2026-11-30/file for it")] == ["private-name"]
    assert [r[2] for r in rows("the zebra lab team")] == ["private-name"]


def test_a_pin_on_a_private_name_is_not_stale_when_the_list_is_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gates, "ALLOW", {("a/*", "private-name"): (1, "reason")})
    monkeypatch.setattr(gates, "ALLOW_NAMES", {})
    monkeypatch.setattr(gates, "ALLOW_TRACKED", {})
    assert gates.apply_allow([], list_loaded=False) == ([], [])
    assert gates.apply_allow([], list_loaded=True)[1] == ["stale pin a/* private-name: 0 hit(s) -- remove it"]


def test_the_name_list_is_read_from_a_file_and_a_missing_list_fails_closed(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {DOCS: "A note about Zebrafish_Lab here.\n", "docs/other.md": "Nothing to see.\n"})
    names = tmp_path / "names.txt"
    names.write_text("# comment\nzebrafish-lab\n", encoding="utf-8")
    rows, problems = gates.run(repo, str(names), True, pins=False)
    assert [(r[0], r[2]) for r in rows] == [(DOCS, "private-name")] and problems == []
    rows, problems = gates.run(repo, None, True, pins=False)
    assert rows == [] and problems and "fails closed" in problems[0]
    assert gates.run(repo, None, False, pins=False) == ([], [])


def test_a_dated_path_a_space_form_and_a_dot_form_are_found_while_a_tag_and_a_tracked_path_pass(tmp_path: Path) -> None:
    names = tmp_path / "names.txt"
    names.write_text("zebrafish-lab\n", encoding="utf-8")
    texts = {
        "docs/dated.md": "Notes in zebrafish-lab/2026-11-30/file.md remain.\n",
        "docs/spaced.md": "The Zebrafish Lab notes.\n",
        "docs/dotted.md": "The zebrafish.lab notes.\n",
        "docs/tag.md": "The format is zebrafish-lab/1 here.\n",
        "docs/tracked.md": "See zebrafish/lab.md for it.\n",
        "zebrafish/lab.md": "Nothing to see.\n",
    }
    repo = _repo(tmp_path / "repo", texts)
    rows, problems = gates.run(repo, str(names), True, pins=False)
    assert sorted(r[0] for r in rows) == ["docs/dated.md", "docs/dotted.md", "docs/spaced.md"] and problems == []


def test_a_missing_list_passes_unless_the_environment_requires_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path / "repo", {DOCS: "Plain product text.\n"})
    monkeypatch.setattr(gates, "REPO_ROOT", repo)
    for table in ("ALLOW", "ALLOW_NAMES", "ALLOW_TRACKED"):
        monkeypatch.setattr(gates, table, {})
    monkeypatch.delenv("MM_PUBLIC_TEXT_DENY_FILE", raising=False)
    monkeypatch.delenv("MM_PUBLIC_TEXT_REQUIRE_LIST", raising=False)
    assert gates.main(["--check"]) == 0
    monkeypatch.setenv("MM_PUBLIC_TEXT_REQUIRE_LIST", "1")
    assert gates.main(["--check"]) == 1


# -- scope ---------------------------------------------------------------------


def test_benchmark_code_web_and_assets_are_scanned_and_generated_data_is_not(tmp_path: Path) -> None:
    for path in ("benchmarks/run.py", "benchmarks/NIAH.md", "web/src/page.tsx", "assets/notes.md", "docs/x.md"):
        assert gates.is_scanned(path), path
    for path in ("web/package-lock.json", "benchmarks/results.json", "ANATOMY.md", "tests/fixtures/x.md", "sdk/spec/a.md"):
        assert not gates.is_scanned(path), path
    line = "# queued as " + Q + "; cd /home/" + "jdoe/work\n"
    repo = _repo(tmp_path, {"benchmarks/run.py": line, "web/page.ts": line, "docs/x.md": line.replace("# ", "")})
    rows, _ = gates.run(repo, pins=False)
    assert sorted({r[0] for r in rows}) == ["benchmarks/run.py", "docs/x.md", "web/page.ts"]


# -- G-3, G-8, G-12 ------------------------------------------------------------


def test_a_dangling_reference_is_reported_only_in_the_roadmap() -> None:
    files = frozenset({"docs/a.md", "src/x.py"})
    line = ["Uses `docs/a.md`, `docs/missing.md` and `elsewhere/dir/f.py`."]
    assert [r[3] for r in gates.dangling_findings(ROAD, line, files)] == ["a path that no tracked file holds (docs/missing.md)"]
    assert gates.dangling_findings(DOCS, line, files) == []


def test_assistant_file_names_and_tracked_data_are_reported() -> None:
    names = [
        "CLA" + "UDE.md",
        "docs/co" + "pilot-notes.md",
        "state/x.d" + "b",
        "lib.s" + "o",
        ".run-ledger.jsonl",
        "docs/guide.md",
        "src/agent.py",
    ]
    assert sorted(r[0] for r in gates.name_findings(names)) == sorted(names[:5])


# -- pins ---------------------------------------------------------------------


def _row(path: str, rule: str = "queue-code") -> tuple[str, int, str, str, str]:
    return (path, 1, rule, "x", "x")


def test_a_pin_allows_up_to_its_count_and_no_more(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gates, "ALLOW", {("a/*", "queue-code"): (2, "reason")})
    monkeypatch.setattr(gates, "ALLOW_NAMES", {})
    monkeypatch.setattr(gates, "ALLOW_TRACKED", {})
    assert gates.apply_allow([_row("a/x"), _row("a/y")]) == ([], [])
    kept, problems = gates.apply_allow([_row("a/x"), _row("a/y"), _row("a/z")])
    assert len(kept) == 3 and problems == []
    assert gates.apply_allow([_row("b/x")])[1] == ["stale pin a/* queue-code: 0 hit(s) -- remove it"]


def test_every_real_pin_has_a_reason_and_a_hit() -> None:
    for table in (gates.ALLOW, gates.ALLOW_NAMES, gates.ALLOW_TRACKED):
        for key, (limit, reason) in table.items():
            assert limit >= 1 and len(reason) > 20, key


# -- the joined tree -----------------------------------------------------------


def test_the_tree_is_clean() -> None:
    rows, problems = gates.run(REPO_ROOT)
    assert rows == [] and problems == [], [f"{r[0]}:{r[1]} {r[2]}" for r in rows[:10]] + problems


def test_a_planted_fault_is_found_and_the_cli_is_green_on_the_tree(tmp_path: Path) -> None:
    clean = _repo(tmp_path / "clean", {DOCS: "Plain product text.\n"})
    dirty = _repo(tmp_path / "dirty", {DOCS: "Queued as " + Q + " here\n"})
    assert gates.run(clean, pins=False) == ([], [])
    rows, _ = gates.run(dirty, pins=False)
    assert [r[2] for r in rows] == ["queue-code"]
    out = subprocess.run(  # noqa: S603
        [sys.executable, str(SCRIPTS / "public_text_gates.py"), "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=200,
        check=False,
    )
    assert out.returncode == 0, out.stdout[-400:]


def _repo(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)  # noqa: S603, S607
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)  # noqa: S603, S607
    return root
