# Copyright 2026 STARGA, Inc.
"""The file ``.mind-mem-sealed/list``: how it is read, checked and written. What it says is in :mod:`mind_mem.sealed_list`.

``{"counter": n, "files": {name: {"is": [digests], "open": [digests]}}, "format": 1}``, then one MAC for each key that opens
it. The counter goes up with each change. The highest one that this account saw is kept outside of the workspace
(:mod:`mind_mem.sealed_mark`), so a list that is gone and a list that is older are refusals.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from typing import TYPE_CHECKING, Any, NoReturn

from . import sealed_mark
from .durable import flush_folder
from .file_share import as_open_as, open_bytes
from .observability import get_logger
from .sealed_names import fold

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .encryption import EncryptionManager

__all__ = ["LIST", "MOST", "Entries", "ListFile", "names_plain", "parsed"]

_log = get_logger("sealed_list")

#: The list below the root of a workspace. It is not in the key folder, which a writer of the corpus may not be able to write.
LIST = os.path.join(".mind-mem-sealed", "list")
_LABEL = b"mind-mem list of sealed files"
#: No list gets here by counting. A higher number was put there, and some can not be written again.
MOST = 2**63 - 1

#: ``name -> {"is": [digests of the sealed bytes], "open": [digests of the plain text of a write window]}``
Entries = dict[str, dict[str, list[str]]]


def parsed(raw: bytes) -> tuple[bytes, dict[str, Any], list[bytes]]:
    """The body of a list, what it says, and its MACs. Raises ``ValueError`` when it is no list."""
    body, _, macs = raw.partition(b"\n")
    try:
        said = json.loads(body)
    except RecursionError as exc:
        raise ValueError("it is no list of sealed files") from exc
    if not isinstance(said, dict) or not isinstance(said.get("files"), dict) or type(said.get("counter")) is not int:
        raise ValueError("it is no list of sealed files")
    if not 0 <= said["counter"] <= MOST:
        raise ValueError("it is no list of sealed files")
    if not all(isinstance(entry, dict) and isinstance(entry.get("is"), list) for entry in said["files"].values()):
        raise ValueError("it is no list of sealed files")
    return body, said, macs.split()


def names_plain(path: str) -> str | None:
    """The workspace above the plain file *path* whose list names it as a sealed one, or ``None``. Asked with no key.

    Each list on the way up is asked: one that somebody put nearer to the file does not hide the one of the workspace.
    The answer is not checked against the MAC. It can only make a caller ask the store, which checks it.
    """
    for given in dict.fromkeys((os.path.abspath(path), os.path.realpath(path))):  # a link can stand in the place of the file
        folder = os.path.dirname(given)
        while True:
            where = os.path.join(folder, LIST)
            if os.path.isfile(where):
                try:
                    with open_bytes(where) as handle:
                        listed = parsed(handle.read())[1]["files"]
                except (OSError, ValueError):
                    return folder  # a list that cannot be read says nothing: the store refuses with its cause
                rel = given[len(folder.rstrip(os.sep)) + 1 :].replace(os.sep, "/")
                if rel in listed or (not rel.isascii() and any(fold(rel) == fold(name) for name in listed)):
                    return folder
            if os.path.dirname(folder) == folder:
                break
            folder = os.path.dirname(folder)
    return None


def _is_shared(path: str) -> bool:
    """True when another system user than the owner can read the file *path*."""
    try:
        return os.name == "posix" and bool(os.stat(path).st_mode & 0o044)
    except OSError:
        return False


class ListFile:
    """The list of the workspace of one :class:`~mind_mem.encryption.EncryptionManager` as a file."""

    def __init__(self, manager: EncryptionManager) -> None:
        self._manager = manager
        self._root = manager.workspace
        self._path = os.path.join(self._root, LIST)
        self._seen: tuple[Any, Entries, int] | None = None
        #: Why the workspace has no list yet, in words. Empty when it has one, or when nobody tried to make it.
        self.not_made = ""

    # -- refusals ------------------------------------------------------------------------------------------------------

    def _refuse(self, why: str, *, cause: str = "sealed_files_changed") -> NoReturn:
        from .storage.refusal import StoreRefused

        raise StoreRefused(
            f"{why}. When you made this change, run: mm seal accept. When you did not, put the files back from a backup: "
            "mind-mem-backup restore --force",
            cause=cause,
            workspace=self._root,
        )

    def _stop(self, why: str, *, cause: str = "workspace_unreadable") -> NoReturn:
        """Refuse for something that the word of the owner does not settle: a path that nobody can read, or no key."""
        from .storage.refusal import StoreRefused

        raise StoreRefused(why, cause=cause, workspace=self._root)

    # -- the keys ------------------------------------------------------------------------------------------------------

    def _pairs(self) -> list[tuple[bytes, bytes]]:
        """The keys of the passphrase, and the other ones while a rotation stands part way."""
        return [self._manager._pair, *self._manager._others]

    @staticmethod
    def _mac_with(pair: tuple[bytes, bytes], label: bytes, body: bytes) -> str:
        return hmac.new(hmac.new(pair[0], label, hashlib.sha256).digest(), body, hashlib.sha256).hexdigest()

    def _is_mine(self, body: bytes, macs: list[bytes]) -> bool:
        previous = self._manager._previous_keys()
        mine = [self._mac_with(pair, _LABEL, body).encode("ascii") for pair in [*self._pairs(), *([previous] if previous else [])]]
        return any(hmac.compare_digest(one, held) for one in mine for held in macs)

    # -- read ----------------------------------------------------------------------------------------------------------

    def exists(self) -> bool:
        """True when something can be read there: a link that leads nowhere is no list."""
        return os.path.exists(self._path)

    def _load(self, *, on_the_word_of_the_owner: bool = False) -> tuple[Entries, int] | None:
        """The entries and the counter, checked; ``None`` when the workspace has no list and this account never saw one.

        With *on_the_word_of_the_owner* an older list, and one that is gone, are no refusals.

        Raises:
            StoreRefused: the list is damaged, changed, older than one that was seen, gone, or not readable.
        """
        try:
            stat = os.stat(self._path)
            mark = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if self._seen is not None and self._seen[0] == mark:
                return self._seen[1], self._seen[2]
            known = sealed_mark.highest(self._root)  # before the list: a writer writes the list first
            with open_bytes(self._path) as handle:
                raw = handle.read()
        except FileNotFoundError:
            return None if on_the_word_of_the_owner else self._gone()
        except OSError as exc:
            self._stop(f"the list of the sealed files ({LIST}) cannot be read ({type(exc).__name__}): let this user read it")
        entries, counter = self._opened(raw)
        if known is not None and counter < known and not on_the_word_of_the_owner:
            if sealed_mark.a_restore_runs():
                return None  # its end writes a new list
            self._refuse(f"the list of the sealed files ({LIST}) is an older one: change {counter}, and {known} was seen here")
        if not known and entries:  # no record, or a damaged one, which has no number
            _log.warning(
                "sealed_list_seen_for_the_first_time",
                workspace=os.path.basename(self._root),
                not_checked="whether an older list was put back before this first look",
            )
        if known is None or counter > known:
            sealed_mark.keep(self._root, counter, raw)
        if known is None or counter >= known:  # an older list is no answer to the next question
            self._seen = (mark, entries, counter)
        return entries, counter

    def _opened(self, raw: bytes) -> tuple[Entries, int]:
        """What the bytes *raw* of the list say, after the check of the MAC. Nothing of another list is taken, no counter either."""
        try:
            body, said, macs = parsed(raw)
        except ValueError:
            self._refuse(f"the list of the sealed files ({LIST}) is damaged")
        if self._is_mine(body, macs):
            files = {name: {"is": list(entry["is"]), "open": list(entry.get("open") or [])} for name, entry in said["files"].items()}
            return files, said["counter"]
        if sealed_mark.was_last(self._root, raw) and not said["files"] and not self._any_sealed():
            return {}, said["counter"]  # the list that this account knows, with nothing sealed: the owner set another passphrase
        why = f"the list of the sealed files ({LIST}) does not open: the passphrase or the salt is another one, or the list was changed"
        self._refuse(why, cause="decrypt_failed")

    def _gone(self) -> tuple[Entries, int] | None:
        """There is no list: ``None`` when this account never saw one, or a restore of a backup puts the files back now."""
        from .key_guard import wait_for_the_keys

        if sealed_mark.a_restore_runs() or sealed_mark.highest(self._root) is None:
            return None
        wait_for_the_keys(self._manager._keys_dir)  # a restore of another process takes the list away for a time
        if os.path.exists(self._path):
            return self._load()
        self._refuse(f"this workspace had a list of its sealed files, and the list ({LIST}) is gone")

    def _any_sealed(self) -> bool:
        from .sealed_walk import sealed_files

        try:
            return bool(sealed_files(self._root)[0])
        except RuntimeError:
            return True

    # -- write ---------------------------------------------------------------------------------------------------------

    def _make_folder(self) -> None:
        folder = os.path.dirname(self._path)
        if not os.path.isdir(folder):
            os.makedirs(folder, mode=0o700, exist_ok=True)
            if _is_shared(os.path.join(self._manager._keys_dir, "salt")):
                as_open_as(folder, self._manager._keys_dir)
            flush_folder(self._root)  # else a power loss takes the list away and leaves the files that need it

    def _save(self, entries: Entries, counter: int) -> None:
        """Write *entries* with a counter above *counter* and above each one that this account saw."""
        from .encryption import _write_key_material

        now = max(counter, sealed_mark.highest(self._root) or 0) + 1
        raw = json.dumps({"counter": now, "files": entries, "format": 1}, sort_keys=True).encode("ascii")
        self._make_folder()
        macs = [self._mac_with(pair, _LABEL, raw).encode("ascii") for pair in self._pairs()]
        like = self._path if self.exists() else os.path.join(self._manager._keys_dir, "salt")
        whole = b"\n".join([raw, *macs]) + b"\n"
        _write_key_material(self._path, whole, like=like)
        sealed_mark.keep(self._root, now, whole)
        self._seen, self.not_made = None, ""
