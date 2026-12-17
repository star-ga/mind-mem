# Copyright 2026 STARGA, Inc.
"""Measure one good-passphrase call for a planted token outside the corpus files, on any source tree.

Run it on a checkout (``PYTHONPATH=<tree>/src python3 tests/f6_plaintext_at_base.py http:_handle_clear``):
it makes a workspace with the ``encrypted`` backend, plants the token in an
entity block, seals the corpus before any index build, runs the entry with the
good passphrase, and prints each file under the workspace outside the corpus
folders (and each file of its own temporary folder) that holds the token.
This is how a row of ``PLAINTEXT_AT_BASE`` in ``tests/test_encrypted_start_good_run.py`` is measured.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile

TOKEN = "zetaftoken"
GOOD = "a-passphrase-long-enough-for-the-kdf"
CORPUS = ("decisions", "tasks", "entities", "intelligence")


def _workspace(root: str) -> str:
    from mind_mem.block_store_encrypted import encrypt_workspace
    from mind_mem.init_workspace import init

    ws = os.path.join(root, "ws")
    os.makedirs(ws)
    with contextlib.redirect_stdout(io.StringIO()):
        init(ws, backend="encrypted")
    with open(os.path.join(ws, "entities", "people.md"), "a", encoding="utf-8") as fh:
        fh.write(f"\n[PER-ALICE]\nType: Person\nName: Alice\nStatus: active\nStatement: Alice owns alpha {TOKEN}.\n")
    assert encrypt_workspace(ws)["failed"] == 0
    return ws


def _call(entry: str, ws: str) -> str:
    if entry == "http:_handle_clear":
        from mind_mem import http_transport

        body = {"confirm": "yes-i-really-want-to-clear", "rationale": "a measurement of the delete journal"}
        status, answer = http_transport._handle_clear(ws, body)
        return json.dumps({"status": status, "answer": answer}, default=str)[:300]
    raise SystemExit(f"no call for {entry!r}")


def _hits(ws: str, tmp: str) -> list[str]:
    found = []
    for root in (ws, tmp):
        for folder, _dirs, names in os.walk(root):
            if root == ws and os.path.relpath(folder, ws).split(os.sep)[0] in CORPUS:
                continue
            for name in names:
                path = os.path.join(folder, name)
                with open(path, "rb") as fh:
                    if TOKEN.encode() in fh.read():
                        found.append(os.path.relpath(path, root) if root == ws else "TMP/" + name)
    return sorted(found)


def main() -> None:
    entry = sys.argv[1]
    os.environ["MIND_MEM_ENCRYPTION_PASSPHRASE"] = GOOD
    os.environ["MIND_MEM_SCOPE"] = "admin"
    with tempfile.TemporaryDirectory() as root:
        tmp = os.path.join(root, "tmp")
        os.makedirs(tmp)
        tempfile.tempdir = tmp
        ws = _workspace(root)
        answer = _call(entry, ws)
        print(json.dumps({"entry": entry, "hits": _hits(ws, tmp), "answer": answer}))


if __name__ == "__main__":
    main()
