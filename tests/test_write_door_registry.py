# Copyright 2026 STARGA, Inc.
"""Registry A: every call in ``src/mind_mem`` that writes or deletes a record is classified (5.0.4 write rule).

Each site is keyed ``(relpath, enclosing qualname, callee)`` with its count,
never a line number, and has a class: create-only, compare-and-set, a
delegate, the undo, an explicit operator rewind, a primitive, an apply file
op, or a non-corpus file. A new unclassified site, a gone site and an unknown
class all fail, so a raw ``store.write_block(...)`` cannot come back unseen.
"""

from __future__ import annotations

import json
import os

from write_class.door_scan import CLASSES, scan

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURE = os.path.join(ROOT, "tests", "fixtures", "write_door_registry.json")


def _registry() -> dict:
    with open(FIXTURE, encoding="utf-8") as handle:
        return json.load(handle)


def test_every_door_call_site_is_classified_and_none_is_gone() -> None:
    found, listed = scan(ROOT), _registry()
    unlisted = {k: n for k, n in found.items() if listed.get(k, {}).get("count") != n}
    gone = sorted(k for k in listed if k not in found)
    assert not unlisted, f"unclassified or changed door call sites (classify them in {FIXTURE}): {unlisted}"
    assert not gone, f"listed door call sites that are gone (remove them from the registry): {gone}"


def test_every_class_is_a_known_class_with_a_reason() -> None:
    bad = {k: v for k, v in _registry().items() if v.get("class") not in CLASSES or not v.get("reason")}
    assert not bad, bad


def test_positive_control_a_planted_raw_write_is_seen(tmp_path) -> None:
    pkg = tmp_path / "src" / "mind_mem"
    pkg.mkdir(parents=True)
    (pkg / "planted.py").write_text("def door(store, block):\n    store.write_block(block)\n", encoding="utf-8")
    assert scan(str(tmp_path)) == {"src/mind_mem/planted.py::door::write_block": 1}


RAW_FIXTURE = os.path.join(ROOT, "tests", "fixtures", "write_raw_registry")  # parts of at most 400 lines


def test_registry_b_every_raw_file_write_is_classified_and_none_writes_the_corpus_outside_the_primitives() -> None:
    """Registry B: every ``open`` in a write mode, ``os.replace``/``rename``/``remove``/``unlink``, ``shutil`` copy,
    move or remove and ``Path.write_*``/``unlink`` in ``src/mind_mem`` is classified with its target. Corpus writes go
    only through the store's primitive (``_atomic_write``), an apply file op, a proposal append, the undo or an
    explicit operator rewind; a raw corpus writer elsewhere has no class to take, so it fails here."""
    from write_class.door_scan import RAW_CLASSES, raw_scan
    from write_class.fixture_parts import load_parts

    listed = load_parts(RAW_FIXTURE)
    found = raw_scan(ROOT)
    unlisted = {k: n for k, n in found.items() if listed.get(k, {}).get("count") != n}
    gone = sorted(k for k in listed if k not in found)
    bad = {k: v.get("class") for k, v in listed.items() if v.get("class") not in RAW_CLASSES or not v.get("reason")}
    assert not unlisted, f"unclassified or changed raw write sites (classify them in {RAW_FIXTURE}): {unlisted}"
    assert not gone and not bad, (gone, bad)


def test_registry_b_positive_control_a_planted_raw_corpus_write_is_seen(tmp_path) -> None:
    from write_class.door_scan import raw_scan

    pkg = tmp_path / "src" / "mind_mem"
    pkg.mkdir(parents=True)
    body = "import os\n\ndef sweep(path, text):\n    with open(path + '.tmp', 'w') as h:\n        h.write(text)\n"
    body += "    os.replace(path + '.tmp', path)\n"
    (pkg / "planted.py").write_text(body, encoding="utf-8")
    assert raw_scan(str(tmp_path)) == {"src/mind_mem/planted.py::sweep::open": 1, "src/mind_mem/planted.py::sweep::os.replace": 1}


def test_registry_a_sees_a_computed_getattr_and_a_module_qualified_primitive(tmp_path) -> None:
    """Permanent cases MRA3 and MRA5: neither shape may leave the registry green."""
    pkg = tmp_path / "src" / "mind_mem"
    pkg.mkdir(parents=True)
    body = "from . import block_store\nfrom .block_store import _atomic_write as aw\n\n"
    body += "def mra3(store, block):\n    getattr(store, 'write_' + 'block')(block)\n\n"
    body += "def mra5(path, text):\n    block_store._atomic_write(path, text)\n\n"
    body += "def alias(path, text):\n    aw(path, text)\n\ndef passed(store):\n    return store.delete_block\n"
    (pkg / "planted.py").write_text(body, encoding="utf-8")
    assert scan(str(tmp_path)) == {
        "src/mind_mem/planted.py::mra3::getattr(?)": 1,
        "src/mind_mem/planted.py::mra5::_atomic_write": 1,
        "src/mind_mem/planted.py::alias::_atomic_write": 1,
        "src/mind_mem/planted.py::passed::delete_block": 1,
    }


def test_registry_b_sees_the_shared_writers_of_file_share(tmp_path) -> None:
    from write_class.door_scan import raw_scan

    pkg = tmp_path / "src" / "mind_mem"
    pkg.mkdir(parents=True)
    body = "from .file_share import atomic_write\nfrom . import file_share\n\n"
    body += "def raw(p, q):\n    atomic_write(p, 'x')\n    file_share.stage_file(q, 'x')\n    file_share.create_beside(p)\n"
    (pkg / "planted.py").write_text(body, encoding="utf-8")
    want = {"src/mind_mem/planted.py::raw::" + c: 1 for c in ("atomic_write", "stage_file", "create_beside")}
    assert raw_scan(str(tmp_path)) == want


def test_registry_b_sees_path_open_links_raw_fd_writes_and_copyfileobj(tmp_path) -> None:
    from write_class.door_scan import raw_scan

    pkg = tmp_path / "src" / "mind_mem"
    pkg.mkdir(parents=True)
    body = "import os, shutil\n\ndef raw(p, q, fd, a, b):\n    p.open('w').write('x')\n    os.link(p, q)\n"
    body += "    os.symlink(p, q)\n    os.write(fd, b'x')\n    os.rmdir(q)\n    shutil.copyfileobj(a, b)\n    p.open().read()\n"
    (pkg / "planted.py").write_text(body, encoding="utf-8")
    want = {
        "src/mind_mem/planted.py::raw::" + c: 1 for c in (".open", "os.link", "os.symlink", "os.write", "os.rmdir", "shutil.copyfileobj")
    }
    assert raw_scan(str(tmp_path)) == want


def test_fixture_parts_stay_under_the_size_rule_and_merge_without_duplicates(tmp_path) -> None:
    """Every fixture file this branch adds is at most 400 lines; the loader refuses a key two parts define."""
    import pytest
    from write_class.fixture_parts import MAX_LINES, load_parts

    fixtures = os.path.join(ROOT, "tests", "fixtures")
    grandfathered = {"ci_jobs_by_run.json", "fact_slots_changed_cases.json"}  # above 400 lines before this branch
    for folder, _dirs, files in os.walk(fixtures):
        for name in files:
            with open(os.path.join(folder, name), "rb") as handle:
                lines = handle.read().count(b"\n")
            assert lines <= MAX_LINES or name in grandfathered, f"{os.path.join(folder, name)} has {lines} lines"
    (tmp_path / "part1.json").write_text('{"a": {"x": 1}}', encoding="utf-8")
    (tmp_path / "part2.json").write_text('{"a": {"x": 2}}', encoding="utf-8")
    with pytest.raises(ValueError, match="twice"):
        load_parts(str(tmp_path))
