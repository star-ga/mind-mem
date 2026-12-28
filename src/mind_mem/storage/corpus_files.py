# Copyright 2026 STARGA, Inc.
"""The local corpus files, read through the store that the factory chooses.

A reader of the local Markdown corpus outside the stores takes its store from
:func:`mind_mem.storage.corpus_store`. So a failed encrypted start refuses here,
before any corpus file is opened, and a sealed file goes through the decrypt
path of the store, not ``parse_file``.
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

from ..block_store import BlockStore, BlockStoreError
from ..path_redact import config_value

T = TypeVar("T")
Reader = Callable[[str], list[dict[str, Any]]]
#: The folder of a workspace with its keys. It is there from the first start of the encrypted store on.
KEY_FOLDER = ".mind-mem-keys"

__all__ = [
    "Reader",
    "at_door",
    "cli_door",
    "corpus_blocks",
    "corpus_files",
    "encryption_selected",
    "has_seal",
    "has_seals",
    "holds_sealed",
    "in_one_thread",
    "is_refusal",
    "is_workspace",
    "one_request",
    "one_search",
    "opened_store",
    "pass_refusal",
    "reader_of",
    "search_reader",
    "refusal_line",
    "refuse_a_gap",
    "refuse_unread_seals",
    "start_backend",
    "start_reader",
    "start_root",
    "starts_once",
    "store_root",
]


#: The stores that :func:`start_reader` started in the open :func:`starts_once`; None outside one.
_STARTED: contextvars.ContextVar[set[tuple[str, str | None]] | None] = contextvars.ContextVar("corpus_starts", default=None)


#: The store that opens the sealed files of a workspace in the open :func:`one_search`; None outside one.
_OPENED: contextvars.ContextVar[dict[str, BlockStore] | None] = contextvars.ContextVar("corpus_opened", default=None)


#: The stores that the door of the open :func:`one_request` started; None outside one.
_AT_DOOR: contextvars.ContextVar[dict[str, BlockStore] | None] = contextvars.ContextVar("corpus_at_door", default=None)


@contextlib.contextmanager
def one_request() -> Iterator[None]:
    """One request of a door: the store that the door starts (:func:`at_door`) is the one that its searches open files with."""
    token = _AT_DOOR.set({})
    try:
        yield
    finally:
        _AT_DOOR.reset(token)


def at_door(workspace: str, store: BlockStore) -> None:
    """Give *store*, which a door started for *workspace*, to the searches of the open :func:`one_request`."""
    if (held := _AT_DOOR.get()) is not None:
        held[workspace] = store


def in_one_thread(work: Callable[..., T]) -> Callable[..., T]:
    """*work* for ONE thread, which opens files with the store of the search or request that hands it over.

    A thread begins with no context, so it would derive the key again. Two threads never share a store: hand over one only.
    """
    held = dict(_OPENED.get() or _AT_DOOR.get() or {})

    def run(*args: Any, **kwargs: Any) -> T:
        token = _AT_DOOR.set(held)
        try:
            return work(*args, **kwargs)
        finally:
            _AT_DOOR.reset(token)

    return run if held else work


@contextlib.contextmanager
def one_search(started: str | None = None, store: BlockStore | None = None) -> Iterator[None]:
    """:func:`starts_once` for a search, which reads and never writes: its readers share the one store that opens sealed files.

    To start that store derives the key, which is slow on purpose. The store and the key are gone when the block ends.

    Args:
        started: A workspace whose store the caller started right before the block.
        store: That store.
    """
    token = _OPENED.set(dict(_AT_DOOR.get() or {})) if _OPENED.get() is None else None
    try:
        held = _OPENED.get()
        if held is not None and started is not None and store is not None:
            held.setdefault(started, store)
        with starts_once(started):
            if held and (seen := _STARTED.get()) is not None:
                for workspace in held:
                    seen.add((workspace, None))
            yield
    finally:
        if token is not None:
            _OPENED.reset(token)


def opened_store(workspace: str, start: Callable[[], BlockStore]) -> BlockStore:
    """The store that opens the sealed files of *workspace*: the one of the open search, else a new one from *start*."""
    held = _OPENED.get()
    if held is None:
        return (_AT_DOOR.get() or {}).get(workspace) or start()
    if workspace not in held:
        held[workspace] = start()
        if (started := _STARTED.get()) is not None:
            started.add((workspace, None))
    return held[workspace]


@contextlib.contextmanager
def starts_once(started: str | None = None) -> Iterator[None]:
    """In this block :func:`start_reader` starts the store of a workspace one time: one search asks one time if it can open.

    It keeps the name of a workspace whose store started, and no store and no key. A start that fails is not kept, so
    each later one refuses too. A block inside another shares its starts. A store that decrypts starts for itself, except
    in a search (:func:`one_search`).

    Args:
        started: A workspace whose store the caller started right before the block.
    """
    seen = _STARTED.get()
    mine: set[tuple[str, str | None]] = set() if seen is None else seen
    token = _STARTED.set(mine) if seen is None else None
    try:
        if started is not None:
            mine.add((started, None))
        yield
    finally:
        if token is not None:
            _STARTED.reset(token)


def encryption_selected(backend: str) -> bool:
    """True when the encrypted store is selected: a passphrase is set, or *backend* is ``encrypted``.

    The one predicate of the selection; the plain path pays one environment read.
    """
    from ..block_store_encrypted import _passphrase

    return bool(_passphrase()) or backend == "encrypted"


def start_backend(workspace: str) -> str:
    """The backend that a start of *workspace* uses, from the config that the factory reads.

    A ``block_store`` section that is not usable (``"block_store": "encrypted"``) or a backend name that the factory
    does not know refuses with the cause ``start_failed``, with or without a passphrase, as
    :func:`mind_mem.storage.get_block_store` raises on it: never the plain store.

    Raises:
        BlockStoreError: the section is malformed or the backend is unknown.
    """
    from . import _SUPPORTED_BACKENDS, _block_store_section, _config_of
    from .refusal import StoreRefused

    section, error = _block_store_section(_config_of(workspace))
    backend = None if error else section.get("backend", "markdown")
    if backend not in _SUPPORTED_BACKENDS:
        why = f"a malformed block_store configuration ({error})" if error else f"an unknown block_store.backend={config_value(backend)!r}"
        raise StoreRefused(
            f"the store of {workspace!r} has {why}",
            cause="start_failed",
            workspace=workspace,
            field="block_store" if error else "block_store.backend",
        )
    return str(backend)


def is_refusal(exc: BaseException) -> bool:
    """True when *exc* is a refusal of the whole store, which no broad handler may turn into a note or an empty result.

    A failed encrypted start and a sealed file that does not decrypt are refusals.
    ``CorpusEncodingError`` is a ``BlockStoreError`` and a ``ValueError``: one
    unreadable file, which a walk skips as before. A ``StoreRefused`` is always a refusal, a wrong
    ``block_store`` section included, which is a ``ValueError`` too.
    """
    from .refusal import StoreRefused

    return isinstance(exc, StoreRefused) or (isinstance(exc, BlockStoreError) and not isinstance(exc, ValueError))


def pass_refusal(exc: BaseException) -> None:
    """Raise *exc* again when it is a refusal (see :func:`is_refusal`): the first statement of a broad handler on a read path."""
    if is_refusal(exc):
        raise exc


def reader_of(store: BlockStore) -> Reader:
    """The per-file reader of *store*: its decrypt path for the encrypted store, else ``parse_file``."""
    from ..block_parser import parse_file
    from ..block_store_encrypted import EncryptedBlockStore

    return store._parse_maybe_encrypted if isinstance(store, EncryptedBlockStore) else parse_file


def holds_record(path: str) -> bool:
    """True when *path* gives a block or is sealed: asked before a store may start, for a folder that nobody took as theirs.

    Raises:
        OSError, ValueError: *path* cannot be read or parsed.
    """
    from ..block_parser import parse_file

    return bool(parse_file(path)) or has_seal(path)


def start_reader(workspace: str, *, root: str | None = None) -> Reader:
    """Start the store of *workspace*, then give ``parse_file``: the reader of a walk whose blocks go to disk or a provider.

    A failed encrypted start refuses here, before the walk opens a file. A sealed
    file still gives no block (as before): its text never reaches a derived file
    in the clear. A walk takes this reader one time and gives it to its helpers.
    Inside :func:`starts_once` a store that started is not started again.

    Raises:
        BlockStoreError: the encrypted store is selected and cannot start.
    """
    from ..block_parser import parse_file
    from . import corpus_store

    started = _STARTED.get()
    if started is None or (workspace, root) not in started:
        store = corpus_store(workspace, root=root)
        if root is None:
            at_door(workspace, store)
            if (held := _OPENED.get()) is not None:
                held.setdefault(workspace, store)
        if started is not None:
            started.add((workspace, root))
    return parse_file


def search_reader(workspace: str, backend: str) -> Reader:
    """Start the store as :func:`start_reader` does, and give the reader of a search: it opens a sealed file too.

    The opened text stays in memory and goes into the answer. A walk that writes what it reads takes :func:`start_reader`.
    With encryption selected each file goes through the store, a plain one too: the store knows which files are sealed ones.

    Raises:
        BlockStoreError: the encrypted store is selected and cannot start, a sealed file is not what its list says or is
            gone, or a file is sealed and no passphrase is set.
    """
    from . import corpus_store

    plain = start_reader(workspace)
    if not encryption_selected(backend):
        refuse_unread_seals(workspace, backend)
        return plain
    store = opened_store(workspace, lambda: corpus_store(workspace))
    _refuse_if_gone(store, workspace)
    return reader_of(store)


def _refuse_if_gone(store: BlockStore, folder: str) -> None:
    from ..block_store_encrypted import EncryptedBlockStore

    if isinstance(store, EncryptedBlockStore):
        store._em._files.refuse_if_gone(folder)


def refuse_a_gap(workspace: str, backend: str, *folders: str) -> None:
    """Refuse when a sealed file of one of the namespace *folders* is gone. A search of an agent asks it for its own ones."""
    from . import corpus_store

    if encryption_selected(backend):
        store = opened_store(workspace, lambda: corpus_store(workspace))
        for folder in folders:
            _refuse_if_gone(store, folder)


def has_seals(workspace: str) -> bool:
    """True when a corpus file of *workspace* is sealed. A workspace that never had a key pays two looks: for the key folder
    and for the list of the sealed files, which is still there when the folder is lost.

    The first bytes of the corpus files are looked at one time for one call of a tool.
    """
    import os

    from ..sealed_file import LIST
    from . import _corpus_has_ciphertext

    if not os.path.isdir(os.path.join(workspace, KEY_FOLDER)) and not os.path.isfile(os.path.join(workspace, LIST)):
        return False
    return _corpus_has_ciphertext(workspace)


def refuse_unread_seals(workspace: str, backend: str) -> None:
    """Refuse a search with no passphrase in a workspace with a sealed file: an answer without that file would look whole.

    A workspace that never had a key pays one look for the key folder.

    Raises:
        StoreRefused: with the cause ``passphrase_missing``.
    """
    from . import _MARKDOWN_BACKENDS
    from .refusal import StoreRefused

    if backend in _MARKDOWN_BACKENDS and not encryption_selected(backend) and has_seals(workspace):
        raise StoreRefused(
            f"files of {workspace!r} are sealed, and the MIND_MEM_ENCRYPTION_PASSPHRASE environment variable is not set",
            cause="passphrase_missing",
            workspace=workspace,
        )


def holds_sealed(workspace: str, backend: str) -> bool:
    """True when the encrypted store is selected and a corpus file is sealed, or the list says that one should be.

    No index holds the words of that file, and what a search writes down holds no word of the question: beside the id of a
    memory it would say what the sealed file is about.
    """
    from . import _corpus_has_ciphertext

    return encryption_selected(backend) and (_corpus_has_ciphertext(workspace) or _seals_are_listed(workspace))


def _seals_are_listed(workspace: str) -> bool:
    """Whether the list names a sealed file. The answer is no check: the store that opens the files makes it.

    A list that is damaged, or gone since this account saw it, counts as one that names a file.
    """
    import os

    from ..file_share import open_bytes
    from ..sealed_file import LIST, parsed
    from ..sealed_mark import highest

    root = os.path.realpath(workspace)
    try:
        with open_bytes(os.path.join(root, LIST)) as handle:
            return bool(parsed(handle.read())[1]["files"])
    except FileNotFoundError:
        return highest(root) is not None
    except (OSError, ValueError, KeyError, TypeError):
        return True


def is_workspace(path: str) -> bool:
    """True when *path* can hold a file of the set: its config, or ANY corpus folder (see ``CORPUS_DIRS``)."""
    import os

    from ..corpus_registry import CORPUS_DIRS

    return os.path.isfile(os.path.join(path, "mind-mem.json")) or any(os.path.isdir(os.path.join(path, d)) for d in CORPUS_DIRS)


def store_root(path: str) -> str | None:
    """The workspace whose store a door starts for *path*, by the one rule of :func:`is_workspace`.

    *path* itself when it is a workspace, else the nearest folder above that holds *path* in its set: a folder
    with ``mind-mem.json``, or a workspace with *path* in one of its corpus folders (``mm vault scan $WS/decisions``,
    with or without the config). None when there is none: no file of the set is under *path*, so there is no store
    to start (and no key folder is made there).
    """
    import os

    from ..corpus_registry import CORPUS_DIRS

    if "\x00" in path:  # names no folder: there is no store to start, and the body refuses the argument
        return None
    here = os.path.realpath(path)
    if is_workspace(here):
        return here
    child, up = here, os.path.dirname(here)
    while up != child:
        if os.path.isfile(os.path.join(up, "mind-mem.json")) or (os.path.basename(child) in CORPUS_DIRS and is_workspace(up)):
            return up
        child, up = up, os.path.dirname(up)
    return None


def start_root(workspace: str) -> Reader | None:
    """Start the store of the workspace that holds *workspace* (see :func:`store_root`) and give reader S; None when there is none.

    The seam gives no reader without a start: with None, a walk starts the store of its own root.

    Raises:
        BlockStoreError: the encrypted store is selected and cannot start.
    """
    import os

    root = store_root(workspace)
    if root is None:
        return None
    read = start_reader(root)
    return read if root == os.path.realpath(workspace) else None


def refusal_line(exc: BaseException, workspace: str) -> str:
    """The ``ERROR:`` line of a CLI refusal: the full message, the cause code and the workspace."""
    cause = getattr(exc, "cause", None) or "start_failed"
    return f"ERROR: {exc} (cause: {cause}; workspace: {getattr(exc, 'workspace', None) or workspace})"


@contextlib.contextmanager
def cli_door(*roots: str | Callable[[], str] | None, searches: bool = False) -> Iterator[Reader | None]:
    """The door of a CLI entry, a wrapper: start the store of EACH root, run the body, and answer a refusal from any depth.

    *roots* are the folders that the entry serves, in order: each argument that names a folder, then the
    program's one environment-or-current-folder resolver when the entry uses it (``mm``: only for a verb that names
    no folder, so a named workspace never starts the current folder). The resolver itself can be given, so that its
    refusal is answered here too. The current folder as an argument (``.``, the default of most entries) is served
    only by the rule of :mod:`mind_mem.workspace_registry`. A refusal, at the door or late
    in the body, prints :func:`refusal_line` on stderr and exits 1, never a traceback. A lock that another program held
    too long is answered the same way. What the body prints passes
    :func:`~mind_mem.terminal_text.plain_output`. With *searches*, for a command that
    answers one question, the body searches with the store of the door (:func:`one_request`). Gives the reader of the
    first root when that root is a workspace itself, else None::

        with cli_door(args.workspace) as read:
            ...
    """
    import os
    import sys

    from ..mind_filelock import LockTimeout
    from ..terminal_text import plain, plain_output
    from ..workspace_registry import names_current_folder, require

    first: Reader | None = None
    named: str | None = None
    try:
        with plain_output(), one_request() if searches else contextlib.nullcontext():
            started: set[str] = set()
            for i, given in enumerate(roots):
                path = given() if callable(given) else given
                root = store_root(path) if path else None
                named = named or path
                if path and names_current_folder(path):
                    require(root or path)  # no root: blocks outside of the folders that make a workspace, or an index alone
                if root is None or root in started:
                    continue
                started.add(root)
                read = start_reader(root)
                if i == 0 and root == os.path.realpath(str(path)):
                    first = read
            yield first
    except BlockStoreError as exc:
        if not is_refusal(exc):
            raise
        print(plain(refusal_line(exc, named or ".")), file=sys.stderr)
        raise SystemExit(1) from exc
    except LockTimeout as exc:
        print(plain(f"ERROR: another program was writing for too long; run the command again to finish. {exc}"), file=sys.stderr)
        raise SystemExit(1) from exc


def corpus_files(workspace: str, *, root: str | None = None) -> tuple[list[str], Reader]:
    """The corpus files of *workspace* and their reader, from one store start.

    *root* is the workspace root of a sub-root (see :func:`mind_mem.storage.corpus_store`).

    Raises:
        BlockStoreError: the encrypted store is selected and cannot start.
    """
    from . import corpus_store

    store = corpus_store(workspace, root=root)
    return store.list_blocks(), reader_of(store)


def corpus_blocks(workspace: str, *, skip: Callable[[Exception], None]) -> list[dict[str, Any]]:
    """Every block of the corpus files of *workspace*; a file that fails to parse goes to *skip*.

    A refusal (see :func:`is_refusal`) is raised, never skipped.
    """
    paths, read = corpus_files(workspace)
    blocks: list[dict[str, Any]] = []
    for path in paths:
        try:
            blocks.extend(read(path))
        except Exception as exc:
            if is_refusal(exc):
                raise
            skip(exc)
    return blocks


def has_seal(path: str) -> bool:
    """True when the file at *path* opens with a ciphertext header. No text is read, so no store starts for it."""
    return seal_kind(path) != ""


def seal_kind(path: str) -> str:
    """How the file at *path* is sealed: ``"passphrase"``, ``"key service"``, or ``""`` for a plain or missing file."""
    from ..encryption import _MAGIC, _MAGIC_KMS
    from ..file_share import open_bytes

    try:
        with open_bytes(path) as handle:
            return {_MAGIC: "passphrase", _MAGIC_KMS: "key service"}.get(handle.read(len(_MAGIC)), "")
    except OSError:
        return ""
