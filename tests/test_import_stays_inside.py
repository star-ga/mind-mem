# Copyright 2026 STARGA, Inc.
"""An import of a note tree takes no text from outside the tree, in any mode, and names what it left out."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from mind_mem import mm_cli
from mind_mem.importers import ImportParseError, run_import
from mind_mem.importers.engine import IMPORTED_CORPUS_FILE

OUTSIDE = "INVENTED-TEXT-OF-AN-OUTSIDE-FILE-4471"
INSIDE = "A normal sentence of the note tree. " * 5

needs_links = pytest.mark.skipif(os.name == "nt", reason="creating a link needs a privilege on Windows")


@pytest.fixture()
def workspace(tmp_path: Path) -> str:
    ws = tmp_path / "ws"
    for sub in ("memory", "decisions", "tasks", "entities", "intelligence"):
        (ws / sub).mkdir(parents=True)
    return str(ws)


def _tree(tmp_path: Path) -> tuple[Path, Path]:
    tree, outside = tmp_path / "tree", tmp_path / "outside"
    tree.mkdir()
    outside.mkdir()
    (tree / "ok.md").write_text(INSIDE, encoding="utf-8")
    (outside / "private.md").write_text(OUTSIDE + " " + INSIDE, encoding="utf-8")
    return tree, outside


def _imported(workspace: str) -> str:
    path = Path(workspace) / IMPORTED_CORPUS_FILE
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _file_link(tree: Path, outside: Path) -> str:
    os.symlink("../outside/private.md", tree / "link.md")
    return "link.md"


def _folder_link(tree: Path, outside: Path) -> str:
    os.symlink(outside, tree / "more")
    return "more"


@needs_links
@pytest.mark.parametrize("system", ["markdown", "agentmem"])
@pytest.mark.parametrize("plant", [_file_link, _folder_link])
def test_the_plain_import_leaves_out_a_link_out_of_the_tree(system: str, plant, tmp_path: Path, workspace: str) -> None:
    tree, outside = _tree(tmp_path)
    name = plant(tree, outside)

    result = run_import(workspace, system, str(tree))

    assert "A normal sentence of the note tree." in _imported(workspace)
    assert OUTSIDE not in _imported(workspace)
    assert result.as_dict()["skipped_files"] == [{"path": name, "reason": "link_leaves_root"}]


@needs_links
@pytest.mark.parametrize("plant", [_file_link, _folder_link])
def test_the_chunked_import_takes_nothing_from_outside(plant, tmp_path: Path, workspace: str) -> None:
    tree, outside = _tree(tmp_path)
    plant(tree, outside)

    try:
        result = run_import(workspace, "markdown", str(tree), chunk_documents=True)
    except ImportParseError as exc:
        assert "symlinked note" in str(exc)
    else:
        assert "A normal sentence of the note tree." in _imported(workspace)
        assert result.as_dict()["skipped_files"]

    assert OUTSIDE not in _imported(workspace)


@needs_links
def test_the_command_reply_lists_the_link(tmp_path: Path, workspace: str, monkeypatch, capsys) -> None:
    tree, outside = _tree(tmp_path)
    _file_link(tree, outside)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", workspace)

    assert mm_cli.main(["import", "--from", "markdown", str(tree)]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["skipped_files"] == [{"path": "link.md", "reason": "link_leaves_root"}]
    assert OUTSIDE not in _imported(workspace)


@needs_links
def test_a_tree_of_only_outside_links_names_them_in_the_error(tmp_path: Path, workspace: str) -> None:
    tree, outside = _tree(tmp_path)
    (tree / "ok.md").unlink()
    _file_link(tree, outside)

    with pytest.raises(ImportParseError, match="link.md"):
        run_import(workspace, "markdown", str(tree))


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
def test_a_pipe_in_the_tree_is_left_out_and_named(tmp_path: Path, workspace: str) -> None:
    tree, _outside = _tree(tmp_path)
    os.mkfifo(tree / "pipe.md")

    result = run_import(workspace, "markdown", str(tree))

    assert result.as_dict()["skipped_files"] == [{"path": "pipe.md", "reason": "not_a_regular_file"}]
    assert result.imported == 1


def test_a_clean_import_reply_has_no_skipped_key(tmp_path: Path, workspace: str) -> None:
    tree, _outside = _tree(tmp_path)

    assert "skipped_files" not in run_import(workspace, "markdown", str(tree)).as_dict()


@needs_links
def test_a_bundle_import_leaves_out_a_link_out_of_the_bundle(tmp_path: Path, workspace: str, monkeypatch) -> None:
    from mind_mem import core_export

    bundle, outside = tmp_path / "bundle", tmp_path / "outside"
    bundle.mkdir()
    outside.mkdir()
    (bundle / "ok.md").write_text("---\ntype: decision\ntitle: A normal concept\n---\n", encoding="utf-8")
    (outside / "c.md").write_text(f"---\ntype: decision\ntitle: {OUTSIDE}\n---\n", encoding="utf-8")
    os.symlink(outside / "c.md", bundle / "link.md")
    skipped: list = []

    blocks = core_export.import_okf_bundle(bundle, skipped=skipped)

    assert [b["_id"].endswith("ok") for b in blocks] == [True]
    assert OUTSIDE not in json.dumps(blocks, default=str)
    assert [(s.path, s.reason) for s in skipped] == [("link.md", "link_leaves_root")]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
def test_a_bundle_import_does_not_wait_on_a_pipe(tmp_path: Path) -> None:
    import subprocess
    import sys

    (tmp_path / "ok.md").write_text("---\ntype: decision\ntitle: t\n---\n", encoding="utf-8")
    os.mkfifo(tmp_path / "pipe.md")
    code = "import sys; from mind_mem.core_export import import_okf_bundle; print(len(import_okf_bundle(sys.argv[1])))"

    done = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, encoding="utf-8", timeout=30)

    assert done.stdout.strip() == "1", done.stderr[-2000:]
