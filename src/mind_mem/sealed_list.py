# Copyright 2026 STARGA, Inc.
"""The list of the sealed files of a workspace: a sealed file cannot be replaced, exchanged or put back unseen.

The MAC of a sealed file says that somebody with the passphrase sealed these bytes. It does not say that they belong at
this path, or that they are the newest ones. Whoever can write into the folder (a sync folder, a file share) could put an
older sealed copy back, exchange two sealed files, or put a plain text in the place of one, and the store took it.

``.mind-mem-sealed/list`` holds, for each sealed file of the workspace, the SHA-256 of its sealed bytes, and a counter that
goes up with each change. A MAC with a key of the passphrase covers both (:mod:`mind_mem.sealed_file`). A read of a file that
the list names refuses when the bytes are other ones, or when a link stands in its place. Each file that this version seals
also carries its own path under its MAC. That there is a list, and its highest counter, is kept outside of the workspace too
(:mod:`mind_mem.sealed_mark`).

The order of a write: the list takes the digest of the new bytes beside the old one, the file is replaced, the list drops
the old one. A stop between two of them leaves a file that the list knows, old or new. Until the next write of that file
the older bytes would be taken too. While a write window holds a file in plain text, the list holds the digests of the plain
texts that the window writes (``open``), made with a key, and takes no other one.

A workspace whose sealed files cannot all be read and opened has no list: one that names a part of them would lock the
others. Until it has one, its files are written in the form of the earlier releases.

What it does not see is in docs/configuration.md. The owner who changed a sealed file by hand (put a copy back, deleted or
renamed one) says so with ``mm seal accept``.
"""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from .file_share import open_bytes
from .mind_filelock import FileLock
from .sealed_file import LIST, Entries, ListFile, names_plain
from .sealed_names import asked_in, fold, is_linked, on_disk, path_in

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .encryption import EncryptionManager

__all__ = ["LIST", "LIST_GONE", "SealedList", "digest", "names_plain", "path_in"]

_PLAIN_LABEL = b"mind-mem plain text of a write window"
LIST_GONE = f"{{}} was sealed for a workspace that has a list of its sealed files, and the list ({LIST}) is gone"
#: How long a read goes on when a file and the list do not fit: a writer can stand between the two.
READ_WAIT, READ_PAUSE = 2.0, 0.02


def digest(data: bytes) -> str:
    """The name of sealed bytes in the list."""
    return hashlib.sha256(data).hexdigest()


class SealedList(ListFile):
    """What the list says of a file, and each change of it."""

    def __init__(self, manager: EncryptionManager) -> None:
        super().__init__(manager)
        self._folds: bool | None = None
        self._above: set[str] = set()
        self._other_spellings: tuple[Any, dict[str, str]] | None = None

    def _entries(self) -> Entries:
        return (self._load() or ({}, 0))[0]

    def _plain_marks(self, text: bytes) -> list[str]:
        """The digests of the plain *text*: with a key, so an older copy of the list does not help to guess it."""
        return [self._mac_with(pair, _PLAIN_LABEL, text) for pair in self._pairs()]

    def change(self, act: Callable[[Entries], None]) -> None:
        """Call *act* with the entries, under the lock of the list, and write them with the next counter.

        With no list it does nothing: only a look at every sealed file makes one (:mod:`mind_mem.sealed_list_whole`).
        """
        if self._load() is None:
            return
        with FileLock(self._path, timeout=30.0):
            if (held := self._load()) is None:
                return
            entries = {name: {"is": list(entry["is"]), "open": list(entry["open"])} for name, entry in held[0].items()}
            act(entries)
            self._save(entries, held[1])

    # -- names ---------------------------------------------------------------------------------------------------------

    def _listed_as(self, rel: str | None) -> str | None:
        """The entry of the file *rel*: its own name, or another spelling of it when no other file has that one."""
        entries = self._entries()
        if rel is None or rel in entries:
            return rel
        if rel.isascii() and not self._ignores_case():
            return None
        if self._other_spellings is None or self._other_spellings[0] is not entries:
            self._other_spellings = entries, {fold(name, self._ignores_case()): name for name in entries}
        known = self._other_spellings[1].get(fold(rel, self._ignores_case()))
        if known is None:
            return None
        there, here = os.path.join(self._root, known), os.path.join(self._root, rel)
        try:
            return known if not os.path.lexists(there) or os.path.samefile(there, here) else None
        except OSError:
            return None

    def name(self, path: str) -> str | None:
        """The name of the file *path* in the list, or the one that it gets there. ``None`` when no list names such a path."""
        rel = path_in(self._root, path)
        return self._listed_as(rel) or rel

    def name_to_bind(self, path: str) -> str | None:
        """The name that a new record of the file *path* carries. ``None`` while the workspace has no list."""
        return None if self._load() is None else self.name(path)

    def listed(self) -> dict[str, str]:
        """The path on the disk of each file that the list names."""
        folders: dict[str, list[str]] = {}
        return {rel: on_disk(self._root, rel, folders) for rel in self._entries()}

    def _ignores_case(self) -> bool:
        from .archive_members import ignores_case

        if self._folds is None:
            self._folds = ignores_case(self._root)
        return self._folds

    def link_in_place(self, path: str) -> str | None:
        """Why *path* does not lead to the file that the list means by this name, or ``None``."""
        asked = self._listed_as(asked_in(self._root, path, self._above))
        if asked is None or asked == self._listed_as(path_in(self._root, path)):
            return None
        return f"{asked!r} is a sealed file, and a link stands in its place"

    # -- the check of a read ---------------------------------------------------------------------------------------------

    def problem(self, path: str, data: bytes, bound: str | None) -> str | None:
        """Why *data*, read from *path*, is not what the list says of it, or ``None``. *bound* is the path under its MAC."""
        from .encryption import has_magic

        held, real = self._load(), path_in(self._root, path)
        if held is None:  # a workspace that has no list yet
            return LIST_GONE.format(repr(real)) if bound is not None and real is not None else None
        if (why := self.link_in_place(path)) is not None or real is None:
            return why
        rel = self._listed_as(real)
        entry = held[0].get(rel) if rel is not None else None
        if not has_magic(data):
            return self._problem_of_plain(rel, entry, data)
        rel, folds = rel or real, self._ignores_case()
        if bound is not None and fold(bound, folds) != fold(rel, folds):
            return f"{rel!r} holds the sealed bytes of {bound!r}"
        if entry is None:
            return f"{rel!r} is sealed and not on the list of the sealed files"
        return None if digest(data) in entry["is"] else f"{rel!r} holds other sealed bytes than the last ones that were written"

    def _problem_of_plain(self, rel: str | None, entry: Mapping[str, list[str]] | None, text: bytes) -> str | None:
        if entry is None or not set(entry["open"]).isdisjoint(self._plain_marks(text) if entry["open"] else ()):
            return None
        if entry["open"]:
            return f"{rel!r} is a sealed file that a stopped write left open, and it holds another text than that write put there"
        return f"{rel!r} is a sealed file, and a plain text stands in its place"

    def read(self, path: str, opened: Callable[[bytes], tuple[bytes, str | None]]) -> bytes:
        """What the file *path* holds, opened with *opened* and checked. A writer between the file and the list is waited for."""
        end = time.monotonic() + READ_WAIT
        while True:
            try:
                with open_bytes(path) as handle:
                    data = handle.read()
            except FileNotFoundError:
                if (missing := self._is_closed(path)) is None:
                    raise
                why = f"{missing!r} is a sealed file, and it is gone"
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

    def refuse_a_link(self, path: str) -> None:
        """Refuse when a link stands in the place of the listed file *path*. Asked before a caller follows the links."""
        if (why := self.link_in_place(path)) is not None:
            self._refuse(why)

    def _is_closed(self, path: str) -> str | None:
        """The name of the file *path*, which is not there, when the list holds it as a sealed one."""
        entries = self._entries()
        names = (self._listed_as(asked_in(self._root, path, self._above)), self._listed_as(path_in(self._root, path)))
        return next((rel for rel in names if rel in entries and not entries[rel]["open"]), None)

    def is_open(self, path: str) -> bool:
        """True when a write window opened the sealed file *path*, or stopped in it: its next write seals it again."""
        return bool(self._entries().get(self.name(path) or "", {}).get("open"))

    def refuse_if_gone(self, below: str) -> None:
        """Refuse when a corpus file of the folder *below* is on the list and not on the disk, or a link stands in its place."""
        from .corpus_registry import CORPUS_DIRS

        prefix = path_in(self._root, os.path.join(below, "x"))
        if prefix is None or self._load() is None:
            return
        tops = tuple(f"{prefix[:-1]}{top}/" for top in CORPUS_DIRS)
        end = time.monotonic() + READ_WAIT
        while gone := [
            rel
            for rel, entry in self._entries().items()
            if rel.startswith(tops) and not entry["open"] and not self._stands(on_disk(self._root, rel))
        ]:
            if time.monotonic() > end:
                self._refuse(f"{len(gone)} sealed file(s) are gone: {', '.join(sorted(gone)[:5])}")
            time.sleep(READ_PAUSE)

    def _stands(self, path: str) -> bool:
        return os.path.lexists(path) and not is_linked(self._root, path)

    # -- the changes -----------------------------------------------------------------------------------------------------

    @contextmanager
    def landing(self, path: str, now: bytes, new: bytes) -> Iterator[None]:
        """Around the replace of *path*, which holds *now*, by the sealed bytes *new*. The caller holds the lock of the file."""
        from .encryption import has_magic

        self.refuse_a_link(path)
        rel = self.name(path)
        if rel is None:
            yield
            return
        sealed, text = ([digest(now)], []) if has_magic(now) else ([], self._plain_marks(now))

        def before(entries: Entries) -> None:
            entries[rel] = {"is": [*sealed, digest(new)], "open": text}

        def after(entries: Entries) -> None:
            entries[rel] = {"is": [digest(new)], "open": []}

        self.change(before)
        yield
        self.change(after)

    @contextmanager
    def opening(self, path: str, text: bytes, *, window: bool) -> Iterator[None]:
        """Around the replace of the sealed file *path* by its plain *text*: for a write *window*, or for good."""
        rel, marks = self.name(path), self._plain_marks(text)
        if rel is None:
            yield
            return

        def before(entries: Entries) -> None:
            entries[rel] = {"is": entries.get(rel, {"is": []})["is"], "open": marks}

        self.change(before)
        yield
        if not window:
            self.forget(path)

    def coming(self, path: str, text: bytes) -> None:
        """A write window puts the plain *text* into the file *path* next. The text that is there now is known too until then."""
        rel = self.name(path)
        if rel is None:
            return
        try:
            with open_bytes(path) as handle:
                there = [handle.read()]
        except FileNotFoundError:
            there = []
        marks = list(dict.fromkeys(mark for held in (*there, text) for mark in self._plain_marks(held)))

        def add(entries: Entries) -> None:
            if there and rel in entries and set(entries[rel]["open"]).isdisjoint(self._plain_marks(there[0])):
                self._refuse(f"{rel!r} was changed by another program while mind-mem wrote it, and the write was stopped")
            entries[rel] = {"is": entries.get(rel, {"is": []})["is"], "open": marks}

        self.change(add)

    def forget(self, *paths: str) -> None:
        """Take *paths* off the list: files that the store removed, emptied or opened for good."""
        entries = self._entries()
        names = {rel for path in paths if (rel := self.name(path)) in entries}

        def drop(held: Entries) -> None:
            for rel in names:
                held.pop(rel, None)

        if names:
            self.change(drop)

    # -- the changes of a rotation -----------------------------------------------------------------------------------------

    def expect(self, coming: Mapping[str, str]) -> None:
        """Take the digest of the next bytes of several files beside those that are there. ``coming`` is by file path."""
        names = {rel: value for path, value in coming.items() if (rel := self.name(path)) is not None}
        there = {rel: self._there(rel) for rel in names.keys() - self._entries().keys()}

        def add(entries: Entries) -> None:
            for rel, value in names.items():
                entry = entries.setdefault(rel, {"is": [], "open": there.get(rel, [])})
                entry["is"] = list(dict.fromkeys([*entry["is"], value]))

        self.change(add)

    def _there(self, rel: str) -> list[str]:
        """The digests of the plain text that stands in the file *rel* now; none when it is sealed."""
        from .encryption import has_magic

        with open_bytes(on_disk(self._root, rel)) as handle:
            data = handle.read()
        return [] if has_magic(data) else self._plain_marks(data)

    def settle(self) -> None:
        """Keep for each file the digest of the bytes that are there. The caller keeps every writer out."""

        def keep(entries: Entries) -> None:
            for rel, entry in entries.items():
                if len(entry["is"]) > 1 or entry["open"]:
                    try:
                        with open_bytes(on_disk(self._root, rel)) as handle:
                            there = digest(handle.read())
                    except OSError:
                        continue
                    if there in entry["is"]:
                        entries[rel] = {"is": [there], "open": []}

        self.change(keep)

    # -- the changes of a restore ------------------------------------------------------------------------------------------

    @contextmanager
    def restoring(self, below: str, snapshot: str | None) -> Iterator[None]:
        """Around a restore of *snapshot* into the folder *below*: the list takes each file that came from it, and drops
        each one that the restore removed. A file that has other bytes than its copy in the snapshot is not taken."""
        there = [rel for rel, path in self.listed().items() if os.path.lexists(path)]
        yield
        if snapshot is None:
            return
        pairs = []
        for folder, _dirs, names in os.walk(snapshot):
            pairs += [(os.path.join(folder, n), os.path.join(below, os.path.relpath(os.path.join(folder, n), snapshot))) for n in names]
        self._take(pairs, there)

    def take(self, paths: Iterable[str]) -> None:
        """A restore wrote the files *paths* from an archive: list them as they are, and drop the names of files that are gone."""
        self._take([(path, path) for path in paths], self._entries())

    def _take(self, pairs: Iterable[tuple[str, str]], there: Iterable[str]) -> None:
        """List each second file of *pairs* that has the bytes of the first one, and drop those of *there* that are gone."""
        taken = self._digests_of(pairs)
        listed = self._entries()
        gone = {rel for rel in there if not os.path.lexists(on_disk(self._root, rel))}
        new = {rel: value for rel, value in taken.items() if not _says(listed.get(rel), value)}
        if not new and not gone:
            return

        def put(entries: Entries) -> None:
            for rel, value in new.items():
                entries.pop(rel, None) if value is None else entries.update({rel: {"is": [value], "open": []}})
            for rel in gone:
                entries.pop(rel, None)

        self.change(put)

    def _digests_of(self, pairs: Iterable[tuple[str, str]]) -> dict[str, str | None]:
        """By name: the digest of each second file of *pairs* that has the bytes of the first one, ``None`` when it is plain."""
        from .encryption import has_magic

        taken: dict[str, str | None] = {}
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
        return taken


def _says(entry: Mapping[str, list[str]] | None, value: str | None) -> bool:
    """True when the list says of a file already that its last bytes have the digest *value* (``None``: that it is plain)."""
    return value is None if entry is None else entry["is"][-1:] == [value] and not entry["open"]
