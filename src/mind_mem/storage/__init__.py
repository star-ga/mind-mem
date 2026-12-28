"""Storage factory for mind-mem block stores (v3.2.0).

Provides the single entry point for constructing a BlockStore from
workspace config: :func:`get_block_store`, and :func:`corpus_store` for a
reader of the local corpus files. Nothing else in the package constructs
``MarkdownBlockStore`` (a test pins it).

Usage::

    from mind_mem.storage import get_block_store

    store = get_block_store("/path/to/workspace")
    store = get_block_store("/path/to/workspace", config={"block_store": {"backend": "encrypted"}})
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable
from typing import Any, cast

from ..block_store import BlockStore, MarkdownBlockStore
from ..config_types import typed
from ..file_share import open_bytes
from ..observability import get_logger
from ..path_redact import config_value
from ..settings_text import once_in_a_call, settings_text
from .refusal import config_refused

__all__ = ["get_block_store", "corpus_store", "iter_active_blocks", "get_active_blocks", "iter_blocks"]

_SUPPORTED_BACKENDS = ("markdown", "encrypted", "postgres")

# Backends whose blocks of record live on the local Markdown corpus (decisions/DECISIONS.md, …): enumerated via the
# ``CORPUS_FILES`` registry; for every other backend (e.g. ``postgres``) the blocks live in the store and are read
# through ``get_block_store(ws).get_all(active_only=True)``. ``encrypted`` belongs here (it wraps the markdown backend
# and its blocks of record are those same corpus files), but the two do NOT share a *reader*: an encrypted corpus
# holds ciphertext, so the file is opened through :func:`_corpus_parse_fn`, never ``parse_file`` directly.
# Membership in this set means "corpus-resident", not "plaintext".
_MARKDOWN_BACKENDS: frozenset[str] = frozenset({"markdown", "encrypted"})

_log = get_logger("storage")


def _load_workspace_config(workspace: str, *, quiet: bool = False) -> dict[str, Any]:
    """Load ``mind-mem.json`` from *workspace*; empty dict on failure.

    The empty dict is a load-bearing *degrade*: with no config the store is
    the local Markdown corpus, so a Postgres workspace with a corrupt config
    reads and writes local files. It is logged with the path and the reason,
    so the downgrade is diagnosable, never invisible.

    Never raises: every caller (including the never-raising
    :func:`_backend_name`) depends on that.

    ``quiet`` is for optional policy probes that do not select a store. Store
    selection keeps the default warning; merely checking whether an inactive
    feature runs must not report a storage-backend fallback that never occurred.
    """
    config_path = os.path.join(os.path.abspath(workspace), "mind-mem.json")
    if not os.path.isfile(config_path):
        return {}
    try:
        raw: Any = json.loads(settings_text(config_path))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        if not quiet:
            _log.warning(
                "workspace_config_unreadable",
                path=config_path,
                error=f"{type(exc).__name__}: {exc}",
                effect="falling back to the default markdown block store",
            )
        return {}
    if not isinstance(raw, dict):
        if not quiet:
            _log.warning(
                "workspace_config_not_an_object",
                path=config_path,
                found=type(raw).__name__,
                effect="falling back to the default markdown block store",
            )
        return {}
    return typed(raw, workspace, quiet=quiet)


def _block_store_section(config: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Validate ``config["block_store"]``; return ``(section, error)``.

    One predicate for both entry points, so :func:`_backend_name` and
    :func:`get_block_store` agree on *whether* the config is malformed
    (``{"block_store": "postgres"}`` once made one read the wrong store and
    the other raise ``AttributeError``). *error* is empty when the section is
    usable; the constructor raises on it, the never-raising router logs and degrades.
    """
    section = config.get("block_store", {})
    if section is None:
        return {}, ""
    if not isinstance(section, dict):
        return {}, f"block_store must be an object, got {type(section).__name__}"
    backend = section.get("backend", "markdown")
    if not isinstance(backend, str):
        return section, f"block_store.backend must be a string, got {type(backend).__name__}"
    return section, ""


def get_block_store(workspace: str, config: dict[str, Any] | None = None) -> BlockStore:
    """Construct and return a BlockStore for *workspace*.

    Reads ``config["block_store"]`` to determine the backend. When *config*
    is ``None`` the factory auto-loads ``<workspace>/mind-mem.json``.

    Args:
        workspace: Absolute or relative path to the mind-mem workspace root.
        config:    Full config dict (the parsed contents of ``mind-mem.json``),
                   or ``None`` to auto-load from disk.

    Returns:
        A :class:`~mind_mem.block_store.BlockStore` instance ready for use.

    With ``MIND_MEM_ENCRYPTION_PASSPHRASE`` set, the ``markdown`` backend (and a
    workspace with no backend set) returns the encrypted store as well.

    Raises:
        BlockStoreError: The ``encrypted`` backend is requested and
                    ``MIND_MEM_ENCRYPTION_PASSPHRASE`` is not set, or the
                    encrypted store cannot start (the cause is named).
        ValueError: The ``block_store.backend`` value is not recognised (a refusal too),
                    or the ``postgres`` backend is selected but ``dsn`` is absent.
        ImportError: The ``postgres`` backend is requested but
                     ``psycopg[binary]`` is not installed.
    """
    if config is None:
        config = _config_of(workspace)
    bs_cfg, cfg_error = _block_store_section(config)
    if cfg_error:
        raise config_refused(workspace, "block_store", f"Malformed block_store configuration: {cfg_error}")
    backend: str = bs_cfg.get("backend", "markdown")

    if backend in _MARKDOWN_BACKENDS:
        return _local_store(workspace, backend)

    if backend == "postgres":
        dsn: str = bs_cfg.get("dsn", "")
        if not dsn:
            raise ValueError("block_store.backend='postgres' requires block_store.dsn to be set in mind-mem.json")
        try:
            from ..block_store_postgres import PostgresBlockStore
        except ImportError as exc:
            raise ImportError('The PostgreSQL backend requires psycopg. Install it with: pip install "mind-mem[postgres]"') from exc

        # v3.9: route through ReplicatedPostgresBlockStore when block_store.replicas is a non-empty list. Reads
        # round-robin to replicas; writes always go to the primary.
        replicas = bs_cfg.get("replicas") or []
        if not isinstance(replicas, list):
            raise ValueError("block_store.replicas must be a list of DSN strings")
        replicas = [r for r in replicas if isinstance(r, str) and r.strip()]
        schema = bs_cfg.get("schema", "mind_mem")
        if replicas:
            from ..block_store_postgres_replica import ReplicatedPostgresBlockStore

            return cast(
                BlockStore,
                ReplicatedPostgresBlockStore(
                    primary_dsn=dsn,
                    replica_dsns=replicas,
                    schema=schema,
                    workspace=workspace,
                ),
            )
        return cast(BlockStore, PostgresBlockStore(dsn=dsn, schema=schema, workspace=workspace))

    known = ", ".join(repr(b) for b in _SUPPORTED_BACKENDS)
    raise config_refused(workspace, "block_store.backend", f"Unknown block_store.backend={config_value(backend)!r}. Supported: {known}")


def _config_of(workspace: str) -> dict[str, Any]:
    """The config a request bound to its context, else ``mind-mem.json`` on disk.

    This factory runs below the recall engine; re-reading the file would let a
    store constructor choose another store than the bound request chose.
    """
    from ..request_context import context_config_for

    bound = context_config_for(workspace)
    return dict(bound) if bound is not None else _load_workspace_config(workspace)


def _local_store(workspace: str, backend: str, *, root: str | None = None) -> BlockStore:
    """The factory branch for a corpus on local files, with the keys of *root* (default: *workspace*).

    The passphrase alone selects the encrypted store too. No passphrase on the ``encrypted``
    backend, or a failed start, raises ``BlockStoreError``; never the plain store.
    """
    from ..block_store_encrypted import _passphrase, start_encrypted_store
    from .corpus_files import encryption_selected

    if encryption_selected(backend):
        return start_encrypted_store(workspace, _passphrase(), key_root=root)
    return MarkdownBlockStore(workspace)


def corpus_store(workspace: str, *, root: str | None = None) -> BlockStore:
    """The store of the local corpus files under *workspace*, from the branch of :func:`get_block_store`.

    A sub-root (a namespace folder, a preview sandbox) passes its workspace *root*: the root's config and keys
    decide, and no key folder or salt is made under the sub-root. On ``postgres`` (its blocks are elsewhere) it
    is the plain store of the local files, as before. A malformed ``block_store`` section or a backend name the factory
    does not know refuses (see :func:`~mind_mem.storage.corpus_files.start_backend`).

    Raises:
        BlockStoreError: the encrypted store is selected and cannot start, or the section is malformed or names an
            unknown backend (the cause is named).
    """
    from .corpus_files import start_backend  # a malformed section or an unknown name refuses: never the plain store

    backend = start_backend(root or workspace)
    return MarkdownBlockStore(workspace) if backend == "postgres" else _local_store(workspace, backend, root=root)


def _backend_name(workspace: str, config: dict[str, Any] | None = None) -> str:
    """Return the configured ``block_store.backend`` for *workspace*.

    Defaults to ``"markdown"`` when no config or no ``block_store`` section
    is present, as :func:`get_block_store` does. Never raises: a malformed
    config degrades to the markdown default, **logged**, decided by
    :func:`_block_store_section`, the predicate the factory rejects on.
    """
    if config is None:
        config = _load_workspace_config(workspace)
    if not isinstance(config, dict):
        _log.warning(
            "block_store_config_malformed",
            reason=f"config must be an object, got {type(config).__name__}",
            effect="degrading to the markdown backend",
        )
        return "markdown"
    bs_cfg, cfg_error = _block_store_section(config)
    if cfg_error:
        # Same predicate get_block_store rejects on; this entry point must not raise (recall, drift, dream and the MCP
        # workspace probe all call it on every request), so it degrades — but audibly, so the degrade is not
        # indistinguishable from "no config".
        _log.warning("block_store_config_malformed", reason=cfg_error, effect="degrading to the markdown backend")
        return "markdown"
    backend = bs_cfg.get("backend", "markdown")
    return backend if isinstance(backend, str) else "markdown"


def _a_file_is_sealed(workspace: str) -> bool:
    from ..corpus_registry import CORPUS_DIRS
    from .corpus_files import has_seal

    return any(
        name.endswith(".md") and has_seal(os.path.join(root, name))
        for folder in CORPUS_DIRS
        for root, _dirs, names in os.walk(os.path.join(workspace, folder))
        for name in names
    )


def _corpus_has_ciphertext(workspace: str, *, sources: Iterable[str] | None = None) -> bool:
    """True when any corpus file the walk reads starts with the encryption marker.

    Probes exactly the paths :func:`_iter_markdown_active_blocks`
    enumerates, so the answer is about the bytes that walk will actually
    read. Cheap: one open + a 6-byte read per discovered corpus file,
    missing files skipped.

    Discovery is :func:`corpus_registry.discover_corpus_files`, the same
    one the enumeration uses — an encrypted ``.md`` sitting in a corpus
    directory under a name the table does not list would otherwise read
    as plaintext here and come back as zero blocks there, silently.
    """
    from ..content_lifecycle import _safe_source_path
    from ..encryption import _MAGIC, has_magic

    if sources is None:  # each file that may be sealed, below the corpus folders too
        # A long call looks again each second: another program can seal a file while it runs.
        look = f"seals of {os.path.realpath(workspace)} at {int(time.monotonic())}"
        return bool(once_in_a_call(look, lambda: _a_file_is_sealed(workspace)))
    paths = sources
    for rel_path in paths:
        path = _safe_source_path(workspace, rel_path)
        if path is None:
            continue
        try:
            with open_bytes(path) as fh:
                if has_magic(fh.read(len(_MAGIC))):
                    return True
        except OSError:
            continue
    return False


def _corpus_parse_fn(workspace: str, backend: str, *, sources: Iterable[str] | None = None) -> Callable[[str], list[dict[str, Any]]]:
    """Return the reader the corpus walk must use for *backend*.

    With no passphrase, ``markdown`` reads its corpus files straight off disk.
    The ``encrypted`` backend, or a set ``MIND_MEM_ENCRYPTION_PASSPHRASE``, reads
    through :class:`~mind_mem.block_store_encrypted.EncryptedBlockStore`, which
    decrypts a file that carries the magic header and passes a plain one through:
    ``parse_file`` on ciphertext finds no block, and every consumer of
    :func:`iter_active_blocks` would report success on an empty corpus.

    The store starts here, before the walk reads any corpus file, also when no
    ciphertext is on disk yet. *sources* is accepted for the callers; the choice
    of reader no longer depends on what the files hold.

    Raises:
        BlockStoreError: the store cannot start (a passphrase under 8 characters,
            a damaged salt, a key directory that cannot be written, or the
            ``encrypted`` backend with no passphrase). Not ``ValueError``: the
            walk skips one file on ``ValueError``, and this is the whole workspace.
    """
    from ..block_parser import parse_file

    if backend not in _MARKDOWN_BACKENDS:
        return parse_file
    from .corpus_files import encryption_selected, opened_store, reader_of, start_backend

    start_backend(workspace)  # a malformed section of the workspace refuses here too, also on the plain path
    if not encryption_selected(backend):
        return parse_file
    return reader_of(opened_store(workspace, lambda: _local_store(workspace, backend)))


def _iter_markdown_active_blocks(
    workspace: str,
    *,
    active_only: bool = True,
    parse: Callable[[str], list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Enumerate blocks from the local Markdown corpus.

    Single source of truth for the markdown-corpus enumeration used by
    the feature layer (scan / governance / export / reindex). Mirrors
    the ``_recall_core`` corpus walk: iterate
    :func:`~mind_mem.corpus_registry.discover_corpus_files`,
    :func:`parse_file` each present file, keep only active blocks, tag
    each with ``_source_file`` / ``_source_label``, and exclude
    unreviewed pending signals (the same ``#429`` rule recall applies).

    Discovery is the table PLUS the ``CORPUS_DIRS`` markdown walk, which
    is what the store reads. Iterating the table alone is what made an
    unnamed corpus-directory file ``get_by_id``-readable and
    recall-invisible (I-14).

    ``active_only=False`` skips both status filters — an explicit
    "everything on disk" enumeration, for a caller that is opening a
    named mailbox rather than searching memory. It is opt-in; every
    existing caller keeps the filtered default.

    *parse* is the per-file reader; it defaults to
    :func:`~mind_mem.block_parser.parse_file`. The ``encrypted`` backend
    passes a decrypting reader (see :func:`_corpus_parse_fn`) so the same
    walk — same file order, same labels, same ``#429`` rule — works on a
    ciphertext corpus.
    """
    # Lazy imports keep this module import-safe (no recall/parse cost at ``import mind_mem.storage`` time) and avoid
    # an import cycle through the recall constants.
    from ..block_parser import get_active, parse_file
    from ..content_lifecycle import _safe_source_path
    from ..corpus_registry import discover_corpus_files

    read = parse_file if parse is None else parse
    blocks: list[dict[str, Any]] = []
    for label, rel_path in discover_corpus_files(workspace):
        path = _safe_source_path(workspace, rel_path)
        if path is None:
            continue
        try:
            parsed = read(path)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            _log.debug("corpus_parse_failed", file=rel_path, error=str(exc))
            continue
        if active_only:
            parsed = get_active(parsed)
            # #429: unreviewed signals are not part of the active corpus.
            if label == "signals":
                parsed = [b for b in parsed if str(b.get("Status", "")).lower() != "pending"]
        for b in parsed:
            b.setdefault("_source_file", rel_path)
            b.setdefault("_source_label", label)
            blocks.append(b)
    return blocks


def iter_active_blocks(workspace: str, config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return the configured backend's active blocks for *workspace*.

    This is the backend-aware enumeration primitive the feature layer
    (scan, governance, export, reindex, dream_cycle, drift) must route
    through instead of hand-rolling a ``parse_file`` over the Markdown
    corpus. It guarantees a Postgres user's blocks are visible to those
    features while leaving the Markdown / SQLite default path byte-for-
    byte unchanged.

    Behaviour:

    * **Markdown / encrypted backend** (the default) — enumerate the
      local Markdown corpus over :data:`CORPUS_FILES`, keep active
      blocks, and tag each with ``_source_file`` / ``_source_label``
      (see :func:`_iter_markdown_active_blocks`). An ``encrypted``
      corpus is decrypted on the way in — the reader comes from
      :func:`_corpus_parse_fn`, not ``parse_file``.
    * **Any other backend** (e.g. ``postgres``) — read every row through
      ``get_block_store(workspace).get_all(active_only=False)`` and hand
      it to :func:`~mind_mem.admissibility.admit_corpus`, so the blocks
      of record in the store are returned and the withheld ones are not.
      The store's own ``active_only`` flag is deliberately not used: see
      the comment in :func:`iter_blocks`.

    Args:
        workspace: Path to the mind-mem workspace root.
        config:    Parsed ``mind-mem.json`` dict, or ``None`` to
                   auto-load from ``<workspace>/mind-mem.json``.

    Returns:
        A list of block dicts (each carrying at least ``_id``). The list
        is fresh on every call; callers may mutate it freely.

    Notes:
        Never raises for a missing / malformed config — it degrades to
        the markdown default. A non-markdown store that itself fails
        (e.g. Postgres unreachable) propagates that store's error, since
        silently returning ``[]`` would hide real blocks from
        governance.
    """
    return iter_blocks(workspace, config=config, active_only=True)


def iter_blocks(workspace: str, config: dict[str, Any] | None = None, *, active_only: bool = True) -> list[dict[str, Any]]:
    """Backend-aware block enumeration, optionally including withheld blocks.

    :func:`iter_active_blocks` is this with ``active_only=True`` and is
    what the feature layer should use. ``active_only=False`` exists for
    the one shape that is *not* a search: opening a named mailbox, where
    the caller asked for specific blocks by construction rather than
    having them retrieved into its context. It is never the recall path.
    """
    if config is None:
        config = _load_workspace_config(workspace)
    backend = _backend_name(workspace, config)
    if backend in _MARKDOWN_BACKENDS:
        return _iter_markdown_active_blocks(workspace, active_only=active_only, parse=_corpus_parse_fn(workspace, backend))
    store = get_block_store(workspace, config=config)
    # Every row, then the admission function, never the store's ``active_only``:
    # (1) "active" is a column, a cache of a governance fact that can be stale or
    # (as ``blocks.active`` was up to 5.0.1) a constant; ``admit_corpus`` is the
    # authority. (2) Admission is not per row: a release decision readmits ids a
    # status withholds, and only a full list lets it apply. Same shape as
    # ``online_trainer.workspace_admitted_ids``.
    blocks = store.get_all(active_only=False)
    if not active_only:
        return blocks
    from ..admissibility import admit_corpus

    return admit_corpus(blocks)


def get_active_blocks(workspace: str, config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Alias of :func:`iter_active_blocks` (companion accessor).

    Provided for call-site readability where ``get_active_blocks`` reads
    more naturally than ``iter_active_blocks`` (the two are identical).
    """
    return iter_active_blocks(workspace, config=config)
