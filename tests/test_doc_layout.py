# Copyright 2026 STARGA, Inc.
"""The split of the large documents loses nothing, and the split tree holds.

The split is made once, by ``python3 scripts/split_docs.py``. These tests run it
on small made documents in a scratch folder, and check the documents of this
tree in the state they are in: one file each (the split of them must pass its own
checks), or split (the lists current, the line limit kept).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import changelog_index  # noqa: E402
import changelog_layout as layout  # noqa: E402
import doc_join  # noqa: E402
import gen_skill_cli_reference as gen  # noqa: E402
import public_text_gates as gates  # noqa: E402
import split_doc_pages as pages  # noqa: E402
import split_docs  # noqa: E402
from doc_md import MAX_LINES, Tree, dead_links, headings, masked  # noqa: E402

CONFIG = "docs/configuration.md"
CLI_DOC = "docs/cli-reference.md"
SOURCES = (layout.CHANGELOG, CLI_DOC, CONFIG, gen.INDEX)
FOLDERS = (layout.CHANGELOG_DIR, *(spec.folder for spec in pages.LAYOUTS), gen.PAGES)
MADE = "## Made section (`made.key`)"


def _markdown(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*.md"))


def _put(root: Path, rel: str, text: str) -> None:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_bytes(text.encode("utf-8"))


def _reference(spec: pages.Layout, other: str) -> str:
    """A made reference page: every heading of the table, links, a fence, repeated subheadings."""
    out = [f"# {spec.title}\n\nIntro with [a guide](guide.md).\n\n"]
    for heading in (*spec.keep, *(h for rows in spec.pages.values() for h in rows)):
        out.append(f"{heading}\n\nWords of {heading[3:]}, see [the other](./{other}) and `[no link](gone.md)`.\n\n")
        out.append("```bash\n## not a heading\n[no link](gone.md)\n```\n\n### Example\n\nAn example.\n\n---\n\n")
    return "".join(out).rstrip("\n") + "\n"


def _changelog() -> str:
    block = lambda name: f"### {name}\n\n" + "".join(f"- {name} item {n}\n" for n in range(250)) + "\n"  # noqa: E731
    return (
        layout.SOURCE_HEADER
        + "## [Unreleased]\n\n### Added\n\n- **A new door:** it opens, see [the guide](docs/guide.md).\n  Second line.\n"
        + "- **A new door:** one more with the same first words.\n- Upgrade note: open the door one time.\n\n"
        + f"### Fixed\n\n- Claude Code, see [the settings]({CONFIG}#example).\n\n"
        + "### Changed — An entry with its own heading\n\nA paragraph, not a list.\n\n"
        + "## [2.0.0] - 2026-01-02\n\nSee [the guide](docs/guide.md#guide).\n\n"
        + block("Added")
        + block("Fixed")
        + "## [1.0.0] - 2026-01-01\n\nBefore [two](#200---2026-01-02).\n\n## Pre-fork history\n\nOld words.\n"
    )


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    """A folder with made documents, one file each, and what they link."""
    _put(tmp_path, layout.CHANGELOG, _changelog())
    _put(tmp_path, CLI_DOC, _reference(pages.LAYOUTS[0], "configuration.md#example-1"))
    _put(tmp_path, CONFIG, _reference(pages.LAYOUTS[1], "cli-reference.md#core-commands"))
    _put(tmp_path, gen.INDEX, gen.render(paged=False)[gen.INDEX])
    _put(tmp_path, "skills/mind-mem/SKILL.md", "# Skill\n")
    _put(tmp_path, "docs/changelog-format.md", "# Changelog format\n")  # the index links it
    _put(tmp_path, "docs/guide.md", "# Guide\n\n[a release](../CHANGELOG.md#100---2026-01-01) [a key](configuration.md#limits)\n")
    return tmp_path


def _split(root: Path) -> dict[str, str]:
    """Split ``root`` as the command does; return the documents as they were."""
    before = {rel: (root / rel).read_text(encoding="utf-8") for rel in SOURCES}
    out = split_docs.build(root)
    assert split_docs.check(root, out, _markdown(root)) == []
    split_docs.write(root, out)
    return before


def _lost(root: Path, before: dict[str, str]) -> list[str]:
    return split_docs._lost(root, Tree(root), before.__getitem__)


def _problems(root: Path, markdown: list[str]) -> list[str]:
    """What a split tree may not have."""
    tree = Tree(root)
    problems = changelog_index.stale(tree)
    problems += [p for f in layout.fragments(tree) for p in layout.fragment_problems(tree, f)]
    family = [layout.CHANGELOG, CLI_DOC, CONFIG, gen.INDEX]
    family += [m for m in markdown if m.startswith(tuple(f + "/" for f in FOLDERS))]
    problems += [f"{m}: {n} lines" for m in family if (n := len(tree.read(m).splitlines())) > MAX_LINES]
    index = tree.read(layout.CHANGELOG)
    problems += [f"{p}: not linked from the index" for r in layout.releases(tree) for p in r.links if f"]({p})" not in index]
    return problems


class TestTheSplit:
    def test_no_byte_is_lost_and_each_place_is_found(self, scratch: Path) -> None:
        before = _split(scratch)
        assert _lost(scratch, before) == []
        for rel in (CLI_DOC, CONFIG):
            assert masked(doc_join.document_text(scratch, rel)) == masked(before[rel])
        tree = Tree(scratch)
        for rel in (CLI_DOC, CONFIG, gen.INDEX):
            want = {h.anchor for h in headings(before[rel].splitlines())}
            assert want <= tree.anchors(rel), f"{rel}: an old anchor is gone"
        for release in ("200---2026-01-02", "100---2026-01-01", "pre-fork-history"):
            assert release in tree.anchors(layout.CHANGELOG)
        assert dead_links(tree, _markdown(scratch)) == []
        assert _problems(scratch, _markdown(scratch)) == []

    def test_every_part_of_a_release_is_linked(self, scratch: Path) -> None:
        _split(scratch)
        index = (scratch / layout.CHANGELOG).read_text(encoding="utf-8")
        parts = sorted(p.name for p in (scratch / "changelog" / "v2.0.0").iterdir())
        assert len(parts) >= 2, "positive control: the long release was not cut"
        assert all(f"](changelog/v2.0.0/{name})" in index for name in parts)
        part = (scratch / "changelog" / "v2.0.0" / "part-1.md").read_text(encoding="utf-8")
        assert "](../../docs/guide.md#guide)" in part

    def test_the_next_release_link_leads_to_each_entry(self, scratch: Path) -> None:
        _split(scratch)
        index = (scratch / layout.CHANGELOG).read_text(encoding="utf-8")
        assert f"]({layout.UNRELEASED_README})" in index
        listed = (scratch / layout.UNRELEASED_README).read_text(encoding="utf-8")
        entries = layout.fragments(Tree(scratch))
        assert len(entries) == 4 and all(f"]({e.rsplit('/', 1)[-1]})" in listed for e in entries)
        assert not [e for e in entries if "claude" in e], "a fragment name that the public-text gate refuses"
        note = [e for e in entries if "- Upgrade note: open the door" in (scratch / e).read_text(encoding="utf-8")]
        assert note == [f"{layout.UNRELEASED_DIR}/added-a-new-door-2.md"], "an upgrade note stays with the entry before it"

    def test_the_version_is_still_read_from_the_index(self, scratch: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from mind_mem.check_version import get_changelog_version

        _split(scratch)
        monkeypatch.chdir(scratch)
        assert get_changelog_version() == "2.0.0"

    @pytest.mark.parametrize(
        "path",
        ["docs/configuration/examples.md", "changelog/v1.0.0.md", f"{gen.PAGES}/recall.md", layout.CHANGELOG],
    )
    def test_control_a_dropped_line_is_seen(self, scratch: Path, path: str) -> None:
        before = _split(scratch)
        lines = (scratch / path).read_text(encoding="utf-8").splitlines(keepends=True)
        words = max(i for i, line in enumerate(lines) if line.strip() and not line.startswith(("#", "[", "R", "```", "-", "|")))
        _put(scratch, path, "".join(lines[:words] + lines[words + 1 :]))
        assert _lost(scratch, before) or changelog_index.stale(Tree(scratch))

    def test_a_page_heading_that_the_index_does_not_link_is_refused(self, scratch: Path) -> None:
        _split(scratch)
        page = scratch / "docs/configuration/examples.md"
        _put(scratch, "docs/configuration/examples.md", page.read_text(encoding="utf-8") + "\n### A later key\n\nLater words.\n")
        with pytest.raises(ValueError, match="no heading with a link to docs/configuration/examples.md#a-later-key"):
            doc_join.document_text(scratch, CONFIG)

    def test_a_split_tree_is_not_split_again(self, scratch: Path) -> None:
        _split(scratch)
        with pytest.raises(SystemExit, match="already split"):
            split_docs.build(scratch)


def _committed(root: Path) -> None:
    name = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    for command in (["init", "-q"], ["add", "-A"], [*name, "commit", "-qm", "one file each"]):
        subprocess.run(["git", *command], cwd=root, check=True)


def _bytes(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file() and ".git" not in p.parts}


#: One planted fault for each rule of ``split_docs.check``: (file, text there, text in its place, the one problem).
FAULTS = {
    "a word of a release": ("changelog/v1.0.0.md", "Before ", "", "the release files joined differ"),
    "a line of an entry": ("changelog/unreleased/added-a-new-door.md", "  Second line.\n", "", "the fragments differ"),
    "the category of an entry": ("changelog/unreleased/fixed-code.md", "### Fixed", "### Security", "the fragments differ"),
    "a word of a page": ("docs/configuration/examples.md", "An example.", "", f"{CONFIG}: its pages joined again differ"),
    "a word of a command": (f"{gen.PAGES}/recall.md", "mm recall", "mm", f"{gen.INDEX}: its pages joined again differ"),
    "an old anchor": (layout.CHANGELOG, "## Pre-fork history\n", "", "the anchor #pre-fork-history is gone"),
    "the line limit": ("docs/configuration/examples.md", "---\n", "---\n" + "\n" * MAX_LINES, f"over {MAX_LINES}"),
    "a dead link": ("docs/configuration/examples.md", "](../cli/core.md", "](../cli/gone.md", "(no file)"),
}


class TestTheRulesOfTheCommand:
    @pytest.mark.parametrize("name", FAULTS)
    def test_check_names_a_planted_fault(self, scratch: Path, name: str) -> None:
        path, old, new, problem = FAULTS[name]
        out = split_docs.build(scratch)
        assert split_docs.check(scratch, out, _markdown(scratch)) == []
        head, found, tail = out[path].rpartition(old)
        assert found, f"{path} does not hold {old!r}"
        problems = split_docs.check(scratch, {**out, path: head + new + tail}, _markdown(scratch))
        assert problems and all(problem in p for p in problems), problems

    def test_main_writes_nothing_when_there_is_a_problem(self, scratch: Path, capsys: pytest.CaptureFixture[str]) -> None:
        _put(scratch, CONFIG, (scratch / CONFIG).read_text(encoding="utf-8") + "\nSee [the gone page](gone.md).\n")
        _committed(scratch)
        before = _bytes(scratch)
        assert split_docs.main(["--root", str(scratch)]) == 1
        assert "gone.md (no file)" in capsys.readouterr().err
        assert _bytes(scratch) == before

    def test_main_splits_and_verify_names_what_is_gone(self, scratch: Path, capsys: pytest.CaptureFixture[str]) -> None:
        _committed(scratch)
        before = _bytes(scratch)
        assert split_docs.main(["--root", str(scratch), "--dry-run"]) == 0
        assert _bytes(scratch) == before
        assert split_docs.main(["--root", str(scratch)]) == 0
        verify = ["--root", str(scratch), "--verify", "HEAD"]
        assert split_docs.main(verify) == 0
        for path in ("changelog/v1.0.0.md", "changelog/unreleased/fixed-code.md", "docs/cli/core.md", f"{gen.PAGES}/recall.md"):
            text = (scratch / path).read_text(encoding="utf-8")
            lines = text.splitlines(keepends=True)
            last = max(i for i, line in enumerate(lines) if line.strip())
            _put(scratch, path, "".join(lines[:last] + lines[last + 1 :]))
            capsys.readouterr()
            assert split_docs.main(verify) == 1, f"{path}: a line is gone and nothing is said"
            assert "differ" in capsys.readouterr().out
            _put(scratch, path, text)
        page = (scratch / "docs/cli/core.md").read_text(encoding="utf-8")
        _put(scratch, "docs/cli/core.md", page.replace("## Core commands", "## Other commands"))
        assert split_docs.main(verify) == 1, "a heading left its page and nothing is said"


class TestOtherText:
    """The documents after more work was joined: a new entry, command and section."""

    def test_a_heading_with_no_page_stops_the_split_and_writes_nothing(self, scratch: Path) -> None:
        _put(scratch, CONFIG, (scratch / CONFIG).read_text(encoding="utf-8") + f"\n{MADE}\n\nMade words.\n")
        with pytest.raises(SystemExit, match="no page for.*Made section"):
            split_docs.build(scratch)
        assert not [f for f in FOLDERS if (scratch / f).exists()]

    def test_a_made_entry_command_and_section_find_their_places(self, scratch: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from mind_mem import mm_cli

        real = mm_cli.build_parser

        def with_made_command():
            parser = real()
            gen._subparsers(parser).add_parser("made-command", help="A made command.")
            return parser

        monkeypatch.setattr(mm_cli, "build_parser", with_made_command)
        _put(scratch, gen.INDEX, gen.render(paged=False)[gen.INDEX])
        text = (scratch / layout.CHANGELOG).read_text(encoding="utf-8")
        _put(scratch, layout.CHANGELOG, text.replace("### Added\n\n", "### Added\n\n- A made entry of the join.\n", 1))
        _put(scratch, CONFIG, (scratch / CONFIG).read_text(encoding="utf-8") + f"\n{MADE}\n\nMade words.\n")
        spec = pages.LAYOUTS[1]
        rows = {**spec.pages, "made": (MADE,)}
        made = pages.Layout(spec.source, spec.folder, spec.title, spec.keep, rows)
        monkeypatch.setattr(pages, "LAYOUTS", (pages.LAYOUTS[0], made))
        before = _split(scratch)
        assert _lost(scratch, before) == []
        assert "Made words." in (scratch / "docs/configuration/made.md").read_text(encoding="utf-8")
        assert "](configuration/made.md#made-section-madekey)" in (scratch / CONFIG).read_text(encoding="utf-8")
        assert (scratch / "changelog/unreleased/added-a-made-entry-of-the-join.md").is_file()
        assert "## mm made-command" in (scratch / f"{gen.PAGES}/made-command.md").read_text(encoding="utf-8")
        assert "](cli/made-command.md#mm-made-command)" in (scratch / gen.INDEX).read_text(encoding="utf-8")

    @pytest.mark.parametrize("above", ["", "## [Unreleased]\n\n"], ids=["no-unreleased", "empty-unreleased"])
    def test_a_release_tree_is_split_with_no_open_entry(self, scratch: Path, above: str, monkeypatch: pytest.MonkeyPatch) -> None:
        """A release gives ``[Unreleased]`` its version and date: the first section is then a release."""
        from mind_mem.check_version import get_changelog_version

        text = (scratch / layout.CHANGELOG).read_text(encoding="utf-8")
        _put(scratch, layout.CHANGELOG, text.replace("## [Unreleased]\n\n", above + "## [2.1.0] - 2026-01-03\n\n", 1))
        before = _split(scratch)
        assert _lost(scratch, before) == []
        assert _problems(scratch, _markdown(scratch)) == [] and dead_links(Tree(scratch), _markdown(scratch)) == []
        assert layout.fragments(Tree(scratch)) == []
        assert "No entry yet." in (scratch / layout.UNRELEASED_README).read_text(encoding="utf-8")
        index = (scratch / layout.CHANGELOG).read_text(encoding="utf-8")
        assert index.index("## [Unreleased]") < index.index("## [2.1.0] - 2026-01-03\n[Release notes](changelog/v2.1.0.md)")
        assert "Upgrade note: open the door" in layout.release_text(Tree(scratch), "2.1.0")
        monkeypatch.chdir(scratch)
        assert get_changelog_version() == "2.1.0"

    def test_a_first_section_that_is_no_release_stops_the_split(self, scratch: Path) -> None:
        text = (scratch / layout.CHANGELOG).read_text(encoding="utf-8")
        _put(scratch, layout.CHANGELOG, text.replace("## [Unreleased]", "## Next", 1))
        with pytest.raises(SystemExit, match="no version in heading '## Next'"):
            split_docs.build(scratch)

    def test_an_entry_outside_a_heading_stops_the_split(self, scratch: Path) -> None:
        text = (scratch / layout.CHANGELOG).read_text(encoding="utf-8")
        _put(scratch, layout.CHANGELOG, text.replace("## [Unreleased]\n\n", "## [Unreleased]\n\nA loose line.\n\n", 1))
        with pytest.raises(SystemExit, match="outside an entry"):
            split_docs.build(scratch)

    def test_a_release_moves_the_entries_into_its_folder(self, scratch: Path) -> None:
        _split(scratch)
        for command in (["init", "-q"], ["add", "-A"]):
            subprocess.run(["git", *command], cwd=scratch, check=True)
        moved = changelog_index.cut_release(scratch, "3.0.0", "2026-02-01")
        assert len(moved) == 4 and layout.fragments(Tree(scratch)) == []
        for rel, text in changelog_index.rendered(Tree(scratch)).items():
            _put(scratch, rel, text)
        assert "## [3.0.0] - 2026-02-01\n[Release notes](changelog/v3.0.0/README.md)" in (scratch / layout.CHANGELOG).read_text(
            encoding="utf-8"
        )
        assert dead_links(Tree(scratch), _markdown(scratch)) == []


def test_the_training_corpus_is_the_same_before_and_after_the_split(scratch: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from train import build_corpus

    monkeypatch.setattr(build_corpus, "REPO", scratch)
    rows = lambda: [[m["content"] for m in row["messages"]] for row in build_corpus._harvest_docs()]  # noqa: E731
    entries = lambda: sorted((question, masked(answer)) for _, question, answer in rows())  # noqa: E731
    before = entries()
    assert len(before) >= 40, "positive control: almost no section found"
    _split(scratch)
    assert entries() == before


class TestThisTree:
    @staticmethod
    def _tracked() -> list[str]:
        return split_docs._tracked_markdown(ROOT)

    def test_it_is_split_as_a_whole_or_not_at_all(self) -> None:
        assert len({(ROOT / folder).is_dir() for folder in FOLDERS}) == 1, f"some of {FOLDERS} are there and some are not"

    def test_no_link_of_a_tracked_page_leads_nowhere(self) -> None:
        markdown = self._tracked()
        assert len(markdown) >= 100, "positive control: almost no page found"
        assert dead_links(Tree(ROOT), markdown) == []

    def test_its_documents_are_in_order(self) -> None:
        if (ROOT / layout.CHANGELOG_DIR).is_dir():
            assert _problems(ROOT, self._tracked()) == []
        else:
            assert split_docs.check(ROOT, split_docs.build(ROOT), self._tracked()) == []

    def test_control_a_dead_link_and_a_long_page_are_seen(self, scratch: Path) -> None:
        _split(scratch)
        _put(scratch, "docs/bad.md", "[gone](gone.md) [no anchor](guide.md#gone)\n")
        assert len(dead_links(Tree(scratch), ["docs/bad.md"])) == 2
        _put(scratch, "docs/cli/long.md", "x\n" * (MAX_LINES + 1))
        assert _problems(scratch, _markdown(scratch)) == [f"docs/cli/long.md: {MAX_LINES + 1} lines"]

    def test_the_gate_counts_a_release_file_with_the_changelog(self, monkeypatch) -> None:
        rows = [(path, 1, "private-name", "", "") for path in ("CHANGELOG.md", "changelog/v4.0.15.md")]
        limit = 3  # a made pin: the real list holds none for the changelog
        monkeypatch.setattr(gates, "ALLOW", {("CHANGELOG.md", "private-name"): (limit, "a made pin")})
        kept, _ = gates.apply_allow(rows * limit)
        assert len(kept) == 2 * limit, "both files count against one pin"
        kept, _ = gates.apply_allow([rows[1]] * limit)
        assert kept == []
