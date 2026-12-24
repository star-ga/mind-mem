# Copyright 2026 STARGA, Inc.
"""Each corpus-reader site refuses a failed encrypted start and touches no corpus file.

The 11 sites that once built the plain Markdown store themselves take their
store from the factory now (:func:`mind_mem.storage.corpus_store`). For each
site and each cause of a failed start (a passphrase under 8 characters, a
damaged salt file, a key directory that cannot be created, the ``encrypted``
backend with no passphrase), the site raises :class:`BlockStoreError` that
names the cause, opens no watched file, and leaves each file's bytes, inode and
mtime as they were. Controls: a good passphrase on the sealed workspace gives
the result of the plain twin (the sites that do not yet are named for their
own row, and a strict test asserts that they still differ), and a workspace
with no passphrase and no encrypted backend opens the plain store with no key
derivation.
"""

from __future__ import annotations

import os
import shutil

import _header_reads
import pytest
from _f6_sites import NAMESPACE_FILE, SITES, build, counting, state, watched
from test_encrypted_start_refuses_doors import CASES, CAUSES, GOOD

from mind_mem import encryption
from mind_mem.block_store import BlockStoreError, MarkdownBlockStore

#: Sites whose good-passphrase result on a sealed corpus is not yet the plain twin's: each reads a sealed
#: file as text elsewhere in its function (a reader outside the store), which the sealed-workspace row owns.
NOT_YET_EQUAL = {
    "entity_prefetch.py:268": "the entity files are read with parse_file",
    "review_preview.py:349": "the diff reads the sealed bytes as text",
}


@pytest.fixture(scope="module")
def pairs(tmp_path_factory):
    built: dict[str, dict[str, str]] = {}

    def get(mode: str) -> dict[str, str]:
        if mode not in built:
            built[mode] = build(str(tmp_path_factory.mktemp(f"f6s-{mode}")), mode)
        return built[mode]

    return get


def _copy(pairs, tmp_path, monkeypatch, mode: str, which: str = "ws") -> str:
    ws = str(tmp_path / which)
    shutil.copytree(pairs(mode)[which], ws, symlinks=True)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    return ws


@pytest.mark.parametrize("site", sorted(SITES))
@pytest.mark.parametrize("case", CASES)
def test_each_site_refuses_each_cause_and_opens_no_corpus_file(pairs, tmp_path, monkeypatch, case, site) -> None:
    mode, cause = case.split(":")
    ws = _copy(pairs, tmp_path, monkeypatch, mode)
    named = _header_reads.begin(cause, ws, CAUSES[cause](ws, monkeypatch))
    before = state(ws)
    with counting(ws) as opens, pytest.raises(BlockStoreError) as caught:
        SITES[site](ws)
    assert named in str(caught.value) and repr(ws) in str(caught.value)
    assert GOOD not in str(caught.value)
    assert opens == [], f"{site} opened corpus files before the refusal: {sorted(set(opens))}"
    assert state(ws) == before


@pytest.mark.parametrize("site", sorted(set(SITES) - set(NOT_YET_EQUAL)))
def test_with_the_good_passphrase_each_site_gives_the_result_of_the_plain_twin(pairs, tmp_path, monkeypatch, site) -> None:
    """The sites of :data:`NOT_YET_EQUAL` are not here: the strict test below asserts that they still differ."""
    sealed = SITES[site](_copy(pairs, tmp_path, monkeypatch, "backend"))
    plain = SITES[site](_copy(pairs, tmp_path, monkeypatch, "backend", "plain"))
    assert sealed == plain


@pytest.mark.parametrize("site", sorted(NOT_YET_EQUAL))
def test_the_sites_named_for_the_sealed_workspace_row_still_differ(pairs, tmp_path, monkeypatch, site) -> None:
    """Strict: when one of them starts to give the twin's result, its name leaves the list above."""
    sealed = SITES[site](_copy(pairs, tmp_path, monkeypatch, "backend"))
    plain = SITES[site](_copy(pairs, tmp_path, monkeypatch, "backend", "plain"))
    assert sealed != plain


@pytest.mark.parametrize("site", sorted(SITES))
def test_a_plain_workspace_opens_the_plain_store_with_no_key_derivation(pairs, tmp_path, monkeypatch, site) -> None:
    """The OFF path: no passphrase and no encrypted backend reads as before, with no PBKDF2 and no key folder."""
    ws = _copy(pairs, tmp_path, monkeypatch, "passphrase", "plain")
    shutil.rmtree(os.path.join(ws, ".mind-mem-keys"))
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    derivations: list[int] = []
    real = encryption._pbkdf2
    monkeypatch.setattr(encryption, "_pbkdf2", lambda *a, **k: derivations.append(1) or real(*a, **k))
    SITES[site](ws)
    assert derivations == [] and not os.path.exists(os.path.join(ws, ".mind-mem-keys"))


def test_a_namespace_root_uses_the_keys_of_the_workspace_root(pairs, tmp_path, monkeypatch) -> None:
    """The sealed namespace file decrypts with the root's keys, and no key folder or salt is made under the namespace."""
    ws = _copy(pairs, tmp_path, monkeypatch, "passphrase")
    assert SITES["namespace_retrieval.py:332"](ws) == ["BEHAVIOR-1"]
    namespace = os.path.dirname(os.path.dirname(os.path.join(ws, NAMESPACE_FILE)))
    made = [root for root, dirs, _ in os.walk(namespace) if ".mind-mem-keys" in dirs]
    assert made == []


def test_the_preview_refuses_before_it_copies_a_file(pairs, tmp_path, monkeypatch) -> None:
    from mind_mem import review_preview

    ws = _copy(pairs, tmp_path, monkeypatch, "backend")
    _header_reads.begin("short-passphrase", ws, CAUSES["short-passphrase"](ws, monkeypatch))
    seeded: list[str] = []
    monkeypatch.setattr(review_preview, "_seed", lambda *a: seeded.append("seed"))
    with pytest.raises(BlockStoreError):
        SITES["review_preview.py:349"](ws)
    assert seeded == []


def test_the_preview_sandbox_makes_no_salt(pairs, tmp_path, monkeypatch) -> None:
    """The sandbox store is built with the workspace root's keys: the salt the sandbox would get is never written."""
    from mind_mem import review_preview

    ws = _copy(pairs, tmp_path, monkeypatch, "backend")
    sandboxes: list[str] = []
    real_seed = review_preview._seed

    def seed(root: str, sandbox: str, targets) -> None:
        sandboxes.append(sandbox)
        assert not os.path.exists(os.path.join(sandbox, ".mind-mem-keys")), "a key folder was made in the sandbox"
        real_seed(root, sandbox, targets)

    monkeypatch.setattr(review_preview, "_seed", seed)
    SITES["review_preview.py:349"](ws)
    assert sandboxes


def test_control_the_counter_sees_a_read_of_the_namespace_file_and_a_proposal_file(pairs, tmp_path, monkeypatch) -> None:
    ws = _copy(pairs, tmp_path, monkeypatch, "backend")
    proposal = next(p for p in watched(ws) if os.sep + os.path.join("intelligence", "proposed") + os.sep in p)
    targets = [os.path.realpath(os.path.join(ws, NAMESPACE_FILE)), proposal]
    with counting(ws) as opens:
        for path in targets:
            with open(path, "rb") as fh:
                fh.read(1)
    assert opens == targets


def test_control_a_direct_plain_store_reads_the_corpus_on_a_failed_start(pairs, tmp_path, monkeypatch) -> None:
    """What the factory replaced: the plain store ignores the failed start and opens corpus files."""
    ws = _copy(pairs, tmp_path, monkeypatch, "backend")
    _header_reads.begin("short-passphrase", ws, CAUSES["short-passphrase"](ws, monkeypatch))
    with counting(ws) as opens:
        MarkdownBlockStore(ws).get_all()
    assert opens


_DECRYPT_SITES = [
    s for s in sorted(SITES) if s.split(":")[0] in ("hybrid_recall.py", "namespace_retrieval.py", "review_evidence.py", "mm_cli.py")
]


@pytest.mark.parametrize("site", _DECRYPT_SITES)
def test_a_sealed_file_that_does_not_decrypt_is_a_refusal_never_a_skipped_file(pairs, tmp_path, monkeypatch, site) -> None:
    """A wrong passphrase starts the store and fails the MAC check: the broad handlers pass that on too."""
    ws = _copy(pairs, tmp_path, monkeypatch, "backend")
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "another-passphrase-long-enough")
    with pytest.raises(BlockStoreError, match="cannot decrypt"):
        SITES[site](ws)
