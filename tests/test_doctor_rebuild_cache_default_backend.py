"""``mm doctor --rebuild-cache`` must not crash on the DEFAULT markdown backend.

REGRESSION. `_cmd_doctor` once bound a name only inside its Postgres arm and read it
again in the `--rebuild-cache` block, so the flag raised ``UnboundLocalError`` on the
default markdown/SQLite workspace: the common path, and the one a Postgres-focused test
never reaches. The rebuild is now the index builder, and it runs on a block-store
workspace only. This test drives the real command on the default backend: it exits 0,
takes no rebuild action and leaves the index as it was.
"""

from __future__ import annotations

import ast
import json
import pathlib
import sqlite3

import mind_mem.mm_cli as mm_cli


def test_rebuild_cache_on_the_markdown_default_takes_no_action(tmp_path, monkeypatch, capsys) -> None:
    from mind_mem.init_workspace import init
    from mind_mem.sqlite_index import build_index, query_index

    ws = tmp_path / "ws"
    ws.mkdir()
    init(str(ws))
    with open(ws / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write("\n[D-20260101-001]\nStatus: active\nStatement: zebras note\n\n")
    build_index(str(ws), incremental=False)
    db = ws / ".mind-mem-index" / "recall.db"

    def rows() -> list[tuple]:
        conn = sqlite3.connect(db)
        try:
            return conn.execute("SELECT id, status, json_blob FROM blocks ORDER BY id").fetchall()
        finally:
            conn.close()

    before = rows()
    assert any(r[0] == "D-20260101-001" for r in before)  # control: the index holds the block
    monkeypatch.chdir(ws)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    monkeypatch.setattr("sys.argv", ["mm", "doctor", "--rebuild-cache"])
    rc = mm_cli.main()
    out = capsys.readouterr().out
    report = json.loads(out[out.index("{") : out.rindex("}") + 1])
    assert rc == 0, report
    assert not [a for a in report["actions"] if "rebuild_cache" in a], report
    assert rows() == before
    assert "D-20260101-001" in {h["_id"] for h in query_index(str(ws), "zebras")}


def test_supersedes_is_reachable_from_the_lineage_cli() -> None:
    """A supported edge kind must be selectable by an operator.

    ``supersedes`` is weighted by the lineage library and treated as a
    staleness-firing contradiction kind, but the ``mm lineage flag --kind`` parser
    omitted it — so the capability existed and the surface did not.
    """
    src = pathlib.Path(mm_cli.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)

    kind_choices: tuple[str, ...] | None = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        names = {kw.arg for kw in node.keywords}
        if not {"choices", "help"} <= names:
            continue
        args = [a for a in node.args if isinstance(a, ast.Constant) and a.value == "--kind"]
        if not args:
            continue
        for kw in node.keywords:
            if kw.arg == "choices" and isinstance(kw.value, ast.Tuple):
                vals = tuple(e.value for e in kw.value.elts if isinstance(e, ast.Constant))
                if "contradicts" in vals:
                    kind_choices = vals

    assert kind_choices is not None, (
        "no `--kind` argument with a choices tuple containing 'contradicts' was found — "
        "the parser moved, so this test cannot see the surface it guards"
    )
    assert "supersedes" in kind_choices, (
        f"`mm lineage flag --kind` offers {kind_choices!r}; 'supersedes' is a supported edge kind and must be selectable"
    )
