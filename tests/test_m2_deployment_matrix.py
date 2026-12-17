"""M2: the namespace-property round trip across every deployment form we ship.

Axes: backend (markdown, encrypted, PostgreSQL) x door (MCP tool in process,
MCP over HTTP with a bearer token, REST) x namespace (workspace, shared, agent,
declared custom root) x caller (owner, other agent, no credential).  Each cell
asserts what a direct get reaches against what a keyword search and a broad
search reach, and prints the scores so a dead probe cannot pass as "0 hits".

The PostgreSQL cells need ``MIND_MEM_TEST_PG_DSN`` (the CI job "postgres
backend" sets it).  Without it they are reported as ``NOT_RUN`` skips, which
is not a pass.  Run with ``-rs`` and read the reasons.

Every cell asserts the INTENDED outcome (``intended``), as two tests: the
direct get (``test_cell_direct``) and the search (``test_cell_search``).  A
half that fails at this head for a named defect carries ``xfail(strict=True)``
with the GAP label (``direct_gaps``, ``search_gaps``): the run reports it as
xfailed, and closing the defect turns it into XPASS, which fails until the mark
is dropped.  The mark sits only on the half that the defect breaks, so a
regression in the other half stays red.  A direct get answers found, miss (the
door's explicit not-found: ``found: false``, REST 404) or error; a crash is
never a miss.  The three gaps of the first build are closed: REST
``GET /v1/block/{id}`` takes the ``namespace`` selector, recall reads encrypted
files through the store's decrypting reader, and an unbound PostgreSQL search
keeps to the namespaces the markdown search reads (its PostgreSQL leg runs only
where ``MIND_MEM_TEST_PG_DSN`` is set; the stand-in store test covers the query).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from tests._m2_matrix_fixture import (
    BROAD_QUERY,
    NAMESPACES,
    PASSPHRASE,
    PROBES,
    Deployment,
    Probe,
    build_workspace,
    pg_unavailable_reason,
    probe_mcp_http_shipped,
    serve,
)

BACKENDS = ("markdown", "encrypted", "postgres")
DOORS = tuple(PROBES)
CALLERS = ("owner", "other", "anon")
# the shipped token maps to the principal "mind-mem-user", whose ACL equals bob's
SHIPPED_CALLERS = {"shipped": "other", "wrongtoken": "anon", "nocred": "anon"}
GAP_ENCRYPTED = "GAP encrypted-workspace-search-reads-ciphertext"
GAP_PG_UNBOUND = "GAP postgres-unbound-search-spans-namespaces"


def intended(door: str, caller: str, nsk: str) -> tuple[str, bool]:
    """The intended outcome, the same for every backend: (direct, searchable-by-this-caller)."""
    ns = NAMESPACES[nsk]
    searchable = ns.policy == "searchable"
    if caller == "anon":
        if door != "mcp_inprocess":
            return "refused", False
        # stdio carries no credential: the operator reads the root corpus and
        # may direct-get any root-bound source, but an agent namespace needs a bound id
        return ("miss" if nsk == "agent" else "found"), searchable and nsk == "workspace"
    if caller == "owner" or nsk == "shared":
        return "found", searchable
    return "miss", False


def direct_gaps(backend: str, door: str, caller: str, nsk: str) -> list[str]:
    """The named defects that break the DIRECT GET of this cell at this head (none open)."""
    return []


def search_gaps(backend: str, door: str, caller: str, nsk: str) -> list[str]:
    """The named defects that break the SEARCH of this cell at this head."""
    gaps = []
    # a cell asserts the broad result too, so one unsearchable searchable-block fails every cell of that caller and door
    if backend == "encrypted" and any(intended(door, caller, k)[1] for k in NAMESPACES):
        gaps.append(GAP_ENCRYPTED)
    if backend == "postgres" and caller == "anon" and door == "mcp_inprocess":
        gaps.append(GAP_PG_UNBOUND)
    return gaps


def check_direct(probe: Probe, backend: str, door: str, caller: str, nsk: str) -> str:
    """Assert the direct get of one cell against the intended outcome; return the evidence line."""
    ns = NAMESPACES[nsk]
    direct, _searchable = intended(door, caller, nsk)
    assert probe.direct == direct, f"direct get of {ns.block_id} via {door} as {caller}: {probe.direct}, intended {direct}"
    return f"M2 direct backend={backend} door={door} caller={caller} ns={nsk} direct={probe.direct}"


def check_search(probe: Probe, backend: str, door: str, caller: str, nsk: str) -> str:
    """Assert the keyword and broad search of one cell against the intended outcome; return the evidence line."""
    ns = NAMESPACES[nsk]
    direct, searchable = intended(door, caller, nsk)
    keyword = dict(probe.keyword)
    broad = dict(probe.broad)
    for form, hits in (("keyword", keyword), ("broad", broad)):
        assert (ns.block_id in hits) == searchable, (
            f"{form} search of {ns.block_id} via {door} as {caller}: {sorted(hits)}, searchable={searchable}"
        )
        if searchable:
            assert hits[ns.block_id] > 0.0, f"{form} score of {ns.block_id} is not positive"
    if direct == "refused":
        assert not keyword and not broad
    else:
        reachable = {n.block_id for k, n in NAMESPACES.items() if intended(door, caller, k)[1]}
        assert set(broad) == reachable, f"broad search leaks or loses blocks: {sorted(broad)} vs {sorted(reachable)}"
    return (
        f"M2 search backend={backend} door={door} caller={caller} ns={nsk} searchable={searchable} "
        f"keyword={list(probe.keyword)} broad={list(probe.broad)}"
    )


def _param(gaps_of: Callable, backend: str, door: str, nsk: str, caller: str, gap_caller: str | None = None) -> object:
    gaps = gaps_of(backend, door, gap_caller or caller, nsk)
    marks = [pytest.mark.xfail(strict=True, raises=AssertionError, reason="; ".join(gaps))] if gaps else []
    return pytest.param(backend, door, nsk, caller, marks=marks, id=f"{backend}-{door}-{nsk}-{caller}")


def _cells(gaps_of: Callable) -> list[object]:
    return [_param(gaps_of, b, d, n, c) for b in BACKENDS for d in DOORS for n in NAMESPACES for c in CALLERS]


def _shipped_cells(gaps_of: Callable) -> list[object]:
    return [_param(gaps_of, b, "mcp_http", n, c, SHIPPED_CALLERS[c]) for b in BACKENDS for n in NAMESPACES for c in SHIPPED_CALLERS]


@pytest.fixture(scope="module", params=BACKENDS)
def deployment(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Deployment]:
    backend = request.param
    if backend == "postgres":
        reason = pg_unavailable_reason()
        if reason:
            pytest.skip(reason)
    mp = pytest.MonkeyPatch()
    try:
        for ws in build_workspace(backend, tmp_path_factory.mktemp(backend)):
            with serve(backend, ws, mp) as dep:
                yield dep
    finally:
        mp.undo()


CELL_ARGS = ("deployment", "door", "nsk", "caller")


@pytest.mark.parametrize(CELL_ARGS, _cells(direct_gaps), indirect=["deployment"])
def test_cell_direct(deployment: Deployment, door: str, nsk: str, caller: str) -> None:
    probe = PROBES[door](deployment, caller, NAMESPACES[nsk], "direct")
    print(check_direct(probe, deployment.backend, door, caller, nsk))


@pytest.mark.parametrize(CELL_ARGS, _cells(search_gaps), indirect=["deployment"])
def test_cell_search(deployment: Deployment, door: str, nsk: str, caller: str) -> None:
    probe = PROBES[door](deployment, caller, NAMESPACES[nsk], "search")
    print(check_search(probe, deployment.backend, door, caller, nsk))


@pytest.mark.parametrize(CELL_ARGS, _shipped_cells(direct_gaps), indirect=["deployment"])
def test_cell_shipped_mcp_http_direct(deployment: Deployment, door: str, nsk: str, caller: str) -> None:
    """MCP over HTTP with the token map the shipped server builds (``_build_http_auth_tokens``), not a test map."""
    probe = probe_mcp_http_shipped(deployment, caller, NAMESPACES[nsk], "direct")
    print(check_direct(probe, deployment.backend, door, SHIPPED_CALLERS[caller], nsk), f"credential={caller}")


@pytest.mark.parametrize(CELL_ARGS, _shipped_cells(search_gaps), indirect=["deployment"])
def test_cell_shipped_mcp_http_search(deployment: Deployment, door: str, nsk: str, caller: str) -> None:
    probe = probe_mcp_http_shipped(deployment, caller, NAMESPACES[nsk], "search")
    print(check_search(probe, deployment.backend, door, SHIPPED_CALLERS[caller], nsk), f"credential={caller}")


@pytest.mark.parametrize("deployment", ["markdown", "encrypted"], indirect=True)
def test_rest_direct_get_without_a_selector_is_a_clean_miss(deployment: Deployment) -> None:
    """With no ``namespace`` the route keeps the ID-only workspace lookup: 404 ``found: false`` for a namespace block, not an error."""
    headers = {"Authorization": f"Bearer {deployment.rest_keys['owner']}"}
    for nsk in ("shared", "agent", "custom"):
        got = deployment.rest_client.get(f"/v1/block/{NAMESPACES[nsk].block_id}", headers=headers)
        assert got.status_code == 404 and got.json()["detail"]["found"] is False, (nsk, got.status_code)


_ENCRYPTED_SEARCH_GAP = pytest.mark.xfail(strict=True, raises=AssertionError, reason=GAP_ENCRYPTED)


@pytest.mark.parametrize(
    "deployment",
    [pytest.param(b, marks=[_ENCRYPTED_SEARCH_GAP] if b == "encrypted" else []) for b in BACKENDS],
    indirect=True,
)
def test_query_forms_are_distinct_and_the_probe_is_live(deployment: Deployment) -> None:
    """The broad query matches every searchable block; the keyword query only its own."""
    probe = PROBES["mcp_inprocess"](deployment, "owner", NAMESPACES["shared"])
    reachable = {n.block_id for k, n in NAMESPACES.items() if intended("mcp_inprocess", "owner", k)[1]}
    assert reachable, "no searchable block: the probe is dead"
    assert {b for b, _ in probe.broad} == reachable
    assert {b for b, _ in probe.keyword} == {NAMESPACES["shared"].block_id}
    assert BROAD_QUERY not in NAMESPACES["shared"].term


@pytest.mark.parametrize("deployment", ["encrypted"], indirect=True)
def test_encrypted_probe_is_live_once_the_workspace_file_is_plaintext(deployment: Deployment) -> None:
    """Positive control for the encrypted cells: the empty result is the ciphertext, not a dead probe."""
    from mind_mem.encryption import EncryptionManager

    ns = NAMESPACES["workspace"]
    path = str(Path(deployment.workspace) / ns.source)
    manager = EncryptionManager(deployment.workspace, PASSPHRASE)
    assert PROBES["mcp_inprocess"](deployment, "owner", ns).broad == (), "ciphertext was searchable: the GAP is closed"
    manager.decrypt_file_in_place(path)
    try:
        hits = dict(PROBES["mcp_inprocess"](deployment, "owner", ns).broad)
    finally:
        manager.encrypt_file(path)
    assert hits.get(ns.block_id, 0.0) > 0.0, f"the encrypted-backend probe found nothing in a plaintext file: {hits}"


# --------------------------------------------------------------------------
# planted controls: each axis, one mutant of the served path, cell must go red
# --------------------------------------------------------------------------


def _red(deployment: Deployment, door: str, nsk: str, caller: str, mutate: Callable[[], None], probe: Callable = None) -> None:
    """The direct get is as intended when built, then wrong once *mutate* breaks the served path."""
    probe = probe or PROBES[door]
    as_caller = SHIPPED_CALLERS.get(caller, caller)
    run = lambda: check_direct(probe(deployment, caller, NAMESPACES[nsk], "direct"), deployment.backend, door, as_caller, nsk)  # noqa: E731
    run()
    mutate()
    with pytest.raises(AssertionError):
        run()


def test_control_namespace_axis_selector_binding_dropped(deployment: Deployment, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.tools import memory_ops

    _red(
        deployment,
        "mcp_inprocess",
        "custom",
        "owner",
        lambda: monkeypatch.setattr(memory_ops, "_namespace_selector", lambda _selector, _config: ("shared", None)),
    )


def test_control_caller_axis_acl_dropped(deployment: Deployment, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.namespaces import NamespaceManager

    _red(
        deployment,
        "mcp_inprocess",
        "custom",
        "other",
        lambda: monkeypatch.setattr(NamespaceManager, "can_read", lambda *_args, **_kwargs: True),
    )


def test_control_door_axis_transport_auth_dropped(deployment: Deployment, monkeypatch: pytest.MonkeyPatch) -> None:
    # each served app holds its verifier: emptying its token map refuses a caller it served
    emptied = lambda verifier: lambda: monkeypatch.setattr(verifier, "tokens", {})  # noqa: E731
    _red(deployment, "mcp_http", "custom", "owner", emptied(deployment.test_verifier))
    _red(deployment, "mcp_http", "custom", "shipped", emptied(deployment.shipped_verifier), probe_mcp_http_shipped)


def test_control_backend_axis_store_unreadable(deployment: Deployment, monkeypatch: pytest.MonkeyPatch) -> None:
    """Break the backend reader of the direct get: encrypted loses its key, PostgreSQL holds no rows, markdown cannot read a source."""
    from mind_mem import block_store_postgres
    from mind_mem.mcp.tools import memory_ops

    def unreadable(*_args: object, **_kwargs: object) -> list:
        raise OSError("source unreadable")

    mutants = {
        "encrypted": lambda: monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE"),
        "postgres": lambda: monkeypatch.setattr(block_store_postgres.PostgresBlockStore, "get_all", lambda *_a, **_k: []),
        "markdown": lambda: monkeypatch.setattr(memory_ops, "_read_direct_source", unreadable),
    }
    _red(deployment, "mcp_inprocess", "custom", "owner", mutants[deployment.backend])


def test_guard_agent_namespace_direct_get_is_own_only(deployment: Deployment) -> None:
    """An ACL read grant on another agent's namespace does not open it to a direct get by selector."""
    acl_path = Path(deployment.workspace) / "mind-mem-acl.json"
    original = acl_path.read_text(encoding="utf-8")
    widened = json.loads(original)
    widened["agents"]["bob"]["read"].append("agents/alice")
    ns = NAMESPACES["agent"]
    try:
        acl_path.write_text(json.dumps(widened), encoding="utf-8")
        assert PROBES["mcp_inprocess"](deployment, "other", ns, "direct").direct == "miss"
    finally:
        acl_path.write_text(original, encoding="utf-8")
    assert PROBES["mcp_inprocess"](deployment, "owner", ns, "direct").direct == "found"


def test_guard_subpath_grant_does_not_open_the_namespace_selector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A grant on ``custom/tasks`` does not open the selector ``custom``; a grant on ``custom`` does.

    Guards the ``can_read(acl_probe)`` check of ``get_block``: without it the
    selector would open on any grant below the namespace root.
    """
    from mind_mem.audit_context import bind_current_agent
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.memory_ops import get_block

    (ws,) = build_workspace("markdown", tmp_path)
    tasks = ws / "custom" / "tasks" / "TASKS.md"
    tasks.parent.mkdir(parents=True)
    tasks.write_text("[T-MXCT-1]\nType: Task\nTitle: sub-path grant fixture\nStatus: active\n\n", encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    monkeypatch.setenv("MIND_MEM_CONFIG", str(ws / "mind-mem.json"))
    acl = json.loads((ws / "mind-mem-acl.json").read_text(encoding="utf-8"))

    def selector_found(grant: str) -> bool:
        acl["agents"]["alice"] = {"namespaces": ["custom"], "read": [grant], "write": []}
        (ws / "mind-mem-acl.json").write_text(json.dumps(acl), encoding="utf-8")
        with bind_current_agent("alice"), use_workspace(str(ws)):
            return json.loads(get_block("T-MXCT-1", namespace="custom")).get("found") is True

    assert selector_found("custom"), "the namespace grant does not open its own selector: the fixture is dead"
    assert not selector_found("custom/tasks"), "the selector custom opened on a sub-path grant"
