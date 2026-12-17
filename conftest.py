"""Shared pytest fixtures for mind-mem test suite."""

import os
import shutil
import sqlite3
import stat
import sys

import pytest

# On Windows, pytest's `tmp_path` / `tmp_path_factory` fixtures use
# `shutil.rmtree` for teardown. When a test has opened a SQLite
# connection inside the temp dir (every mind-mem recall / indexing
# path does), the connection handle keeps the `.db` file locked —
# Windows then returns WinError 32 on the delete, `shutil.rmtree`
# raises `PermissionError`, and the whole test is marked failed
# even when the test assertions themselves passed. Linux and macOS
# unlink open FDs silently so the same code works there.
#
# We monkey-patch `shutil.rmtree` to always pass an `onerror` handler
# that clears the read-only bit and retries once; if the retry still
# fails (connection still held), we swallow the error and move on.
# The orphan gets reaped by the OS on process exit.
if sys.platform == "win32":
    _orig_rmtree = shutil.rmtree

    def _tolerant_rmtree(path, ignore_errors=False, onerror=None, onexc=None, *args, **kwargs):
        def _handler(func, target, exc_info):
            try:
                os.chmod(target, stat.S_IWRITE)
                func(target)
            except (PermissionError, OSError, FileNotFoundError):
                pass

        try:
            return _orig_rmtree(path, ignore_errors=True, onerror=_handler, *args, **kwargs)
        except (PermissionError, OSError):
            return None

    shutil.rmtree = _tolerant_rmtree

ROOT = os.path.dirname(__file__)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from mind_mem.init_workspace import init as init_workspace  # noqa: E402


def _sqlite_has_load_extension() -> bool:
    """Some Python builds (notably the python.org macOS installer) omit the
    sqlite ``--enable-loadable-sqlite-extensions`` build flag, which means
    `sqlite_vec.load(conn)` cannot run. Tests that exercise the vector
    backend depend on this capability and must be skipped in that case —
    the production code already degrades to BM25-only recall on the same
    platforms, so skipping mirrors real-world behaviour.
    """
    try:
        conn = sqlite3.connect(":memory:")
        try:
            if not hasattr(conn, "enable_load_extension"):
                return False
            conn.enable_load_extension(True)
            conn.enable_load_extension(False)
            return True
        finally:
            conn.close()
    except (sqlite3.NotSupportedError, AttributeError):
        return False


_HAS_LOAD_EXT = _sqlite_has_load_extension()


def pytest_collection_modifyitems(config, items):
    """Skip vector-backend tests on Python builds without sqlite loadable
    extensions. Identifying heuristic: the test module imports
    `sqlite_vec` or the test id contains `niah` / `vector` / `semantic`."""
    if _HAS_LOAD_EXT:
        return
    skip_marker = pytest.mark.skip(reason="sqlite without loadable extensions — vector backend unavailable")
    for item in items:
        # Module-level skip: anything that mentions sqlite_vec in its
        # source. Fall back to name-based heuristic so we still catch
        # parametric suites like test_niah.py that load sqlite_vec
        # transitively via the recall path.
        module_file = getattr(item.module, "__file__", None)
        if module_file:
            try:
                with open(module_file, "r", encoding="utf-8") as f:
                    source = f.read()
            except OSError:
                source = ""
        else:
            source = ""
        lowered_id = item.nodeid.lower()
        needs_vector = "sqlite_vec" in source or "niah" in lowered_id or "_vector" in lowered_id or "semantic" in lowered_id
        if needs_vector:
            item.add_marker(skip_marker)


@pytest.fixture
def workspace(tmp_path):
    """Create and return an initialized mind-mem workspace."""
    ws = str(tmp_path / "workspace")
    os.makedirs(ws)
    init_workspace(ws)
    return ws


#: Test modules that approve, through a transport door, proposals an
#: unidentified caller made. ``approve_apply``, ``approve_edge`` and
#: ``approve_entity_merge`` refuse a blank approver of a blank proposal
#: (separation of duties, ``mind_mem.approval_identity``), so these modules
#: approve as a named reviewer. Listed here, not marked in each module, so
#: no test module grows for it.
_REVIEWER_MODULES = frozenset(
    {
        "test_core_export_wiring",
        "test_correction_supersede_loop",
        "test_e3_apply_provenance_refusal",
        "test_event_fanout_wiring",
        "test_governed_signal_and_edge",
        "test_importers_quarantine",
        "test_lint_autofix",
        "test_lint_wiring",
        "test_m4_closed_set_slots",
        "test_mcp_entity_merge",
        "test_mcp_graph_hitl",
        "test_readback_every_door",
        "test_undo_operator_steps",
        "test_undo_rollback_close",
    }
)


@pytest.fixture
def reviewer_identity():
    """Approve as the named reviewer ``test-reviewer`` (the approver only, not a principal).

    Binding a whole principal would also narrow what the other tools may
    read; ``approving_as`` names the APPROVER and nothing else.
    """
    from mind_mem.approval_identity import approving_as

    with approving_as("test-reviewer") as reviewer:
        yield reviewer


@pytest.fixture(autouse=True)
def _reviewer_for_listed_modules(request):
    """Enter :func:`reviewer_identity` for every test of a :data:`_REVIEWER_MODULES` module."""
    if request.node.path.stem not in _REVIEWER_MODULES:
        yield
        return
    request.getfixturevalue("reviewer_identity")
    yield


_REST_MODULE = "mind_mem.api.rest"

#: Modules whose helpers (``_load_server``, a snapshot in ``setUp``) write the
#: process environment directly and carry no ``monkeypatch``. Each of their
#: tests runs inside a restore of the whole environment, so a failed test
#: cannot skip it. Listed here, not changed in each module, so no test module
#: grows for it; a new module takes ``monkeypatch.setenv`` and is not listed.
_ENV_RESTORED_MODULES = frozenset(
    {
        "test_dialogue_diversity",
        "test_edge_cases",
        "test_fts_fallback",
        "test_http_auth_fail_closed",
        "test_mcp_integration",
        "test_mcp_server",
        "test_mcp_v140",
    }
)


@pytest.fixture(autouse=True)
def _no_mind_mem_env_leak(request):
    """Fail the test that leaves a ``MIND_MEM_*`` variable changed.

    A leaked config path or workspace decides the v4 flags of every later
    test in the same process, so a test then goes red for an edit it never
    saw. Names only in the message, never a value. Autouse fixtures start
    first and end last, so the monkeypatch of the test is already undone.
    """
    from unittest import mock

    before = {k: v for k, v in os.environ.items() if k.startswith("MIND_MEM_")}
    rest_loaded = _REST_MODULE in sys.modules
    if request.node.path.stem in _ENV_RESTORED_MODULES:
        with mock.patch.dict(os.environ):
            yield
    else:
        yield
    after = {k: v for k, v in os.environ.items() if k.startswith("MIND_MEM_")}
    leaked = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    if not rest_loaded and _REST_MODULE in sys.modules and "MIND_MEM_WORKSPACE" in leaked:
        # The first import of the REST module builds its app, which sets the workspace variable once per process.
        leaked.remove("MIND_MEM_WORKSPACE")
    if leaked:
        for k in leaked:
            if k in before:
                os.environ[k] = before[k]
            else:
                os.environ.pop(k, None)
        pytest.fail("test left MIND_MEM_* variables changed: " + ", ".join(leaked), pytrace=False)
