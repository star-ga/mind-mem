# Copyright 2026 STARGA, Inc.
"""The list of the sealed files of a workspace: a sealed file cannot be replaced, exchanged or put back unseen.

The MAC of a sealed file says that somebody with the passphrase sealed these bytes. It does not say that they belong at
this path, or that they are the newest ones. Whoever can write into the folder (a sync folder, a file share) could put an
older sealed copy back, exchange two sealed files, or put a plain text in the place of one, and the store took it.

``.mind-mem-sealed/list`` holds, for each sealed file of the workspace, the SHA-256 of its sealed bytes, and a counter that
goes up with each change. A MAC with a key of the passphrase covers both. A read of a file that the list names refuses when
the bytes are other ones. Each file that this version seals also carries its own path under its MAC, so a list that is gone
is noticed: a file of that form and no list is a refusal.

The order of a write: the list takes the digest of the new bytes beside the old one, the file is replaced, the list drops
the old one. A stop between two of them leaves a file that the list knows, old or new. Until the next write of that file
the older bytes would be taken too. While a write window holds a file in plain text, the list says so (``open``).

What it does not see: a plain file that the list never named (a workspace can hold both kinds), the snapshots below
``intelligence/applied/``, and a whole workspace that is put back together with its list.

The owner who changed a sealed file by hand (put a copy back, deleted or renamed one) says so with ``mm seal accept``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, NoReturn

from .file_share import open_bytes
from .mind_filelock import FileLock
from .observability import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .encryption import EncryptionManager

__all__ = ["LIST", "LIST_GONE", "SealedList", "digest", "names_plain", "path_in"]

_log = get_logger("sealed_list")

#: The list below the root of a workspace. It is not in the key folder, which a writer of the corpus may not be able to write.
LIST = os.path.join(".mind-mem-sealed", "list")
_LABEL = b"mind-mem list of sealed files"
_NOT_LISTED = "intelligence/applied/"
LIST_GONE = f"{{}} was sealed for a workspace that has a list of its sealed files, and the list ({LIST}) is gone"
#: How long a read goes on when a file and the list do not fit: a writer can stand between the two.
READ_WAIT, READ_PAUSE = 2.0, 0.02

#: ``path -> {"is": [digests], "open": bool}``
Entries = dict[str, dict[str, Any]]


def digest(data: bytes) -> str:
    """The name of sealed bytes in the list."""
    return hashlib.sha256(data).hexdigest()


def path_in(root: str, path: str) -> str | None:
    """The one spelling of *path* below the workspace *root* (``/`` between the parts, Unicode NFC).

    ``None`` for a path that no list names: outside of the workspace, below a state folder, or in a snapshot.
    """
    real = os.path.realpath(path)
    if not real.startswith(root + os.sep):
        return None
    rel = unicodedata.normalize("NFC", real[len(root) + 1 :].replace(os.sep, "/"))
    return None if rel.startswith((".", _NOT_LISTED)) else rel


def _parsed(raw: bytes) -> tuple[bytes, dict[str, Any], list[bytes]]:
    """The body of a list, what it says, and its MACs. Raises ``ValueError`` when it is no list."""
    body, _, macs = raw.partition(b"\n")
    said = json.loads(body)
    if not isinstance(said, dict) or not isinstance(said.get("files"), dict) or not isinstance(said.get("counter"), int):
        raise ValueError("it is no list of sealed files")
    return body, said, macs.split()


def names_plain(path: str) -> bool:
    """True when the list of a workspace above the plain file *path* names it as a sealed one. Asked with no key.

    The answer is not checked against the MAC. It can only make a caller ask the store, which checks it.
    """
    folder = os.path.dirname(os.path.realpath(path))
    while True:
        where = os.path.join(folder, LIST)
        if os.path.isfile(where):
            try:
                with open_bytes(where) as handle:
                    entry = _parsed(handle.read())[1]["files"].get(path_in(folder, path) or "")
            except (OSError, ValueError):
                return True  # a list that cannot be read says nothing: the store refuses with its cause
            return entry is not None and not entry.get("open")
        if os.path.dirname(folder) == folder:
            return False
        folder = os.path.dirname(folder)


class SealedList:
    """The list of the workspace of one :class:`~mind_mem.encryption.EncryptionManager`."""

    def __init__(self, manager: EncryptionManager) -> None:
        self._manager = manager
        self._root = manager.workspace
        self._path = os.path.join(self._root, LIST)
        self._seen: tuple[Any, Entries, int] | None = None
        self._folds: bool | None = None

    # -- the file ------------------------------------------------------------------------------------------------------

    def _macs(self, body: bytes) -> list[str]:
        """The MAC of *body* under the key of the passphrase, and under the other key while a rotation stands part way."""
        return [self._mac_with(pair, body) for pair in (self._manager._pair, *self._manager._others)]

    @staticmethod
    def _mac_with(pair: tuple[bytes, bytes], body: bytes) -> str:
        return hmac.new(hmac.new(pair[0], _LABEL, hashlib.sha256).digest(), body, hashlib.sha256).hexdigest()

    def exists(self) -> bool:
        return os.path.lexists(self._path)

    def _load(self) -> tuple[Entries, int] | None:
        """The entries and the counter, checked; ``None`` when there is no list."""
        try:
            stat = os.stat(self._path)
            mark = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if self._seen is not None and self._seen[0] == mark:
                return self._seen[1], self._seen[2]
            with open_bytes(self._path) as handle:
                raw = handle.read()
        except FileNotFoundError:
            return None
        try:
            body, said, macs = _parsed(raw)
        except ValueError:
            self._refuse(f"the list of the sealed files ({LIST}) is damaged")
        previous = self._manager._previous_keys()
        mine = [*self._macs(body), *([] if previous is None else [self._mac_with(previous, body)])]
        if not any(hmac.compare_digest(one, held.decode("ascii", "replace")) for one in mine for held in macs):
            if said["files"] or self._any_sealed():
                why = f"the list of the sealed files ({LIST}) does not open: the passphrase is another one, or the list was changed"
                self._refuse(why, cause="decrypt_failed")
            said = {"files": {}, "counter": said["counter"]}  # nothing is sealed, and the passphrase was changed: a new list
        self._seen = (mark, said["files"], said["counter"])
        return said["files"], said["counter"]

    def _any_sealed(self) -> bool:
        from .sealed_walk import sealed_files

        try:
            return bool(sealed_files(self._root)[0])
        except RuntimeError:
            return True

    def _refuse(self, why: str, *, cause: str = "sealed_files_changed") -> NoReturn:
        from .storage.refusal import StoreRefused

        raise StoreRefused(
            f"{why}. When you made this change, run: mm seal accept. When you did not, put the files back from a backup",
            cause=cause,
            workspace=self._root,
        )

    def _stop(self, why: str) -> NoReturn:
        """Refuse for something that the word of the owner does not settle: a path that nobody can read."""
        from .storage.refusal import StoreRefused

        raise StoreRefused(why, cause="workspace_unreadable", workspace=self._root)

    def _save(self, entries: Entries, counter: int) -> None:
        from .encryption import _write_key_material

        body = json.dumps({"counter": counter, "files": entries, "format": 1}, sort_keys=True, ensure_ascii=False).encode("utf-8")
        os.makedirs(os.path.dirname(self._path), mode=0o700, exist_ok=True)
        _write_key_material(self._path, b"\n".join([body, *(mac.encode("ascii") for mac in self._macs(body))]) + b"\n")
        self._seen = None

    def change(self, act: Callable[[Entries], None]) -> None:
        """Call *act* with the entries, under the lock of the list, and write them with the next counter."""
        os.makedirs(os.path.dirname(self._path), mode=0o700, exist_ok=True)
        with FileLock(self._path, timeout=30.0):
            entries, counter = self._load() or ({}, 0)
            entries = {path: {"is": list(entry["is"]), "open": bool(entry.get("open"))} for path, entry in entries.items()}
            act(entries)
            self._save(entries, counter + 1)

    # -- names ---------------------------------------------------------------------------------------------------------

    def name(self, path: str) -> str | None:
        """The path under which the list names the file *path* (see :func:`path_in`)."""
        rel = path_in(self._root, path)
        entries = (self._load() or ({}, 0))[0]
        if rel is None or rel in entries or not self._ignores_case():
            return rel
        return next((known for known in entries if known.casefold() == rel.casefold()), rel)

    def listed(self) -> dict[str, str]:
        """The path on the disk of each file that the list names."""
        return {rel: os.path.join(self._root, rel) for rel in (self._load() or ({}, 0))[0]}

    def _ignores_case(self) -> bool:
        from .archive_members import ignores_case

        if self._folds is None:
            self._folds = ignores_case(self._root)
        return self._folds

    # -- the check of a read ---------------------------------------------------------------------------------------------

    def problem(self, path: str, data: bytes, bound: str | None) -> str | None:
        """Why *data*, read from *path*, is not what the list says of it, or ``None``. *bound* is the path under its MAC."""
        from .encryption import has_magic

        rel = path_in(self._root, path)
        if rel is None:
            return None
        rel, held = self.name(path) or rel, self._load()
        if held is None:
            if bound is not None:
                return LIST_GONE.format(repr(rel))
            return None  # a workspace that this version could not write to yet
        entry = held[0].get(rel)
        if not has_magic(data):
            return None if entry is None or entry.get("open") else f"{rel!r} is a sealed file, and a plain text stands in its place"
        if bound is not None and bound != rel and not (self._ignores_case() and bound.casefold() == rel.casefold()):
            return f"{rel!r} holds the sealed bytes of {bound!r}"
        if entry is None:
            return f"{rel!r} is sealed and not on the list of the sealed files"
        return None if digest(data) in entry["is"] else f"{rel!r} holds other sealed bytes than the last ones that were written"

    def read(self, path: str, opened: Callable[[bytes], tuple[bytes, str | None]]) -> bytes:
        """What the file *path* holds, opened with *opened* and checked. A writer between the file and the list is waited for."""
        end = time.monotonic() + READ_WAIT
        while True:
            try:
                with open_bytes(path) as handle:
                    data = handle.read()
            except FileNotFoundError:
                if not self._is_closed(path):
                    raise
                why = f"{self.name(path)!r} is a sealed file, and it is gone"
            else:
                plain, bound = opened(data)
                found = self.problem(path, data, bound)
                if found is None:
                    return plain
                why = found
            if time.monotonic() > end:
                self._refuse(why)
            self._seen = None
            time.sleep(READ_PAUSE)

    def refuse_a_change(self, path: str, data: bytes, bound: str | None) -> None:
        """Refuse when *data*, the bytes of *path*, are not what the list says. The caller holds the lock of the file."""
        if (why := self.problem(path, data, bound)) is not None:
            self._refuse(why)

    def _is_closed(self, path: str) -> bool:
        entry = (self._load() or ({}, 0))[0].get(self.name(path) or "")
        return entry is not None and not entry.get("open")

    def is_open(self, path: str) -> bool:
        """True when a write window opened the sealed file *path*, or stopped in it: its next write seals it again."""
        entries = (self._load() or ({}, 0))[0]
        return bool(entries.get(self.name(path) or "", {}).get("open"))

    def refuse_if_gone(self, below: str) -> None:
        """Refuse when a corpus file of the folder *below* is on the list and not on the disk."""
        from .corpus_registry import CORPUS_DIRS

        prefix = path_in(self._root, os.path.join(below, "x"))
        if prefix is None or self._load() is None:
            return
        tops = tuple(f"{prefix[:-1]}{top}/" for top in CORPUS_DIRS)
        end = time.monotonic() + READ_WAIT
        while gone := [
            rel
            for rel, entry in (self._load() or ({}, 0))[0].items()
            if rel.startswith(tops) and not entry.get("open") and not os.path.lexists(os.path.join(self._root, rel))
        ]:
            if time.monotonic() > end:
                self._refuse(f"{len(gone)} sealed file(s) are gone: {', '.join(sorted(gone)[:5])}")
            time.sleep(READ_PAUSE)

    # -- the changes -----------------------------------------------------------------------------------------------------

    @contextmanager
    def landing(self, path: str, now: bytes, new: bytes) -> Iterator[None]:
        """Around the replace of *path*, which holds *now*, by the sealed bytes *new*. The caller holds the lock of the file."""
        from .encryption import has_magic

        rel = self.name(path)
        if rel is None:
            yield
            return
        was_sealed = has_magic(now)

        def before(entries: Entries) -> None:
            entries[rel] = {"is": [*([digest(now)] if was_sealed else []), digest(new)], "open": not was_sealed}

        def after(entries: Entries) -> None:
            entries[rel] = {"is": [digest(new)], "open": False}

        self.change(before)
        yield
        self.change(after)

    @contextmanager
    def opening(self, path: str, *, window: bool) -> Iterator[None]:
        """Around the replace of the sealed file *path* by its plain text: for a write *window*, or for good."""
        rel = self.name(path)
        if rel is None:
            yield
            return

        def before(entries: Entries) -> None:
            entries[rel] = {"is": entries.get(rel, {"is": []})["is"], "open": True}

        self.change(before)
        yield
        if not window:
            self.forget(path)

    def forget(self, *paths: str) -> None:
        """Take *paths* off the list: files that the store removed, emptied or opened for good."""
        entries = (self._load() or ({}, 0))[0]
        names = {rel for path in paths if (rel := self.name(path)) in entries}

        def drop(held: Entries) -> None:
            for rel in names:
                held.pop(rel, None)

        if names:
            self.change(drop)

    def expect(self, coming: Mapping[str, str]) -> None:
        """Take the digest of the next bytes of several files beside those that are there. ``coming`` is by file path."""
        names = {rel: value for path, value in coming.items() if (rel := self.name(path)) is not None}

        def add(entries: Entries) -> None:
            for rel, value in names.items():
                entry = entries.setdefault(rel, {"is": [], "open": not self._is_sealed(rel)})
                entry["is"] = list(dict.fromkeys([*entry["is"], value]))

        self.change(add)

    def settle(self) -> None:
        """Keep for each file the digest of the bytes that are there. The caller keeps every writer out."""

        def keep(entries: Entries) -> None:
            for rel, entry in entries.items():
                if len(entry["is"]) > 1 or entry.get("open"):
                    try:
                        with open_bytes(os.path.join(self._root, rel)) as handle:
                            there = digest(handle.read())
                    except OSError:
                        continue
                    if there in entry["is"]:
                        entries[rel] = {"is": [there], "open": False}

        self.change(keep)

    @contextmanager
    def restoring(self, below: str, snapshot: str | None) -> Iterator[None]:
        """Around a restore of *snapshot* into the folder *below*: the list takes each file that came from it, and drops
        each one that the restore removed. A file that has other bytes than its copy in the snapshot is not taken."""
        there = {rel for rel in (self._load() or ({}, 0))[0] if os.path.lexists(os.path.join(self._root, rel))}
        yield
        if snapshot is None:
            return
        pairs = []
        for folder, _dirs, names in os.walk(snapshot):
            pairs += [(os.path.join(folder, n), os.path.join(below, os.path.relpath(os.path.join(folder, n), snapshot))) for n in names]
        self._take(pairs, there)

    def take(self, paths: Iterable[str]) -> None:
        """A restore wrote the files *paths* from an archive: list them as they are, and drop the names of files that are gone."""
        self._take([(path, path) for path in paths], list((self._load() or ({}, 0))[0]))

    def _take(self, pairs: Iterable[tuple[str, str]], there: Iterable[str]) -> None:
        """List each second file of *pairs* that has the bytes of the first one, and drop those of *there* that are gone."""
        from .encryption import has_magic

        taken: dict[str, str | None] = {}
        listed = (self._load() or ({}, 0))[0]
        for source, path in pairs:
            rel = self.name(path)
            if rel is None or not os.path.isfile(path):
                continue
            with open_bytes(source) as one, open_bytes(path) as other:
                data = one.read()
                if data != other.read():
                    continue
            if not has_magic(data):
                taken[rel] = None
            elif self._manager.form_of(data) is not None:
                taken[rel] = digest(data)
        gone = {rel for rel in there if not os.path.lexists(os.path.join(self._root, rel))}
        new = {rel: value for rel, value in taken.items() if value != (listed.get(rel, {}).get("is") or [None])[-1]}
        if not new and not gone:
            return

        def put(entries: Entries) -> None:
            for rel, value in new.items():
                entries.pop(rel, None) if value is None else entries.update({rel: {"is": [value], "open": False}})
            for rel in gone:
                entries.pop(rel, None)

        self.change(put)

    def _is_sealed(self, rel: str) -> bool:
        from .storage.corpus_files import has_seal

        return has_seal(os.path.join(self._root, rel))
