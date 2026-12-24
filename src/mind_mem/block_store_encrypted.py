# Copyright 2026 STARGA, Inc.
"""EncryptedBlockStore — transparent at-rest encryption for Markdown
corpora (v3.0.0 — GH #504).

Wraps any :class:`BlockStore` with an EncryptionManager: reads decrypt
a ciphertext file on the way through the parser, and writes give the
inner store the key for its read-modify-write, so a sealed file stays
sealed on disk and a governed apply against an encrypted workspace
behaves exactly as it does against a plain one.

Activation is opt-in via the ``MIND_MEM_ENCRYPTION_PASSPHRASE`` env
var. Unset, the factory returns the plain BlockStore; set, it returns this
store or raises :class:`BlockStoreError`, never the plain store.

**Scope notes:**

- This ships the Markdown-file wrapper, *not* SQLCipher for the FTS5
  / sqlite-vec indices. A fully encrypted index requires the
  ``pysqlcipher3`` optional dep; left for a later patch so this
  change can land without new deps. Operators who want the
  index-level protection should keep the workspace on an encrypted
  filesystem (LUKS, FileVault, BitLocker).

- Encryption is a no-op for files that don't start with a mind-mem
  ciphertext magic (:func:`encryption.has_magic`, which covers both the
  legacy ``MMENC1`` record and the opt-in ``MMKMS1`` KMS envelope
  record) — this keeps existing unencrypted
  workspaces readable during rollout, and a write to a file the
  operator has left in plaintext leaves it in plaintext. A corpus
  file that does not exist yet follows its neighbours — created
  sealed in a migrated workspace, plain in one that holds no
  ciphertext yet (see :meth:`EncryptedBlockStore._keyed_target`).

- ``encrypt_workspace(workspace)`` is provided as a one-shot
  migration helper that walks every Markdown file under the corpus
  directories and encrypts each in-place.
"""

from __future__ import annotations

import copy
import os
from contextlib import contextmanager, nullcontext
from typing import Any, Iterator, Optional, cast

from . import key_check
from .admission import require_admission, require_delete_admission, require_restore_admission
from .block_lookup import with_sealed_reader
from .block_parser import get_active, get_by_id
from .block_provenance import extract_provenance
from .block_store import BlockStore, InnerCreateMixin, MarkdownBlockStore, _resolve_block_file, undo_landing_on_error
from .file_share import open_bytes
from .observability import get_logger
from .restore_watch import refuse_if_restored, settled
from .sealed_text import key_held
from .storage.refusal import StoreRefused, cause_of_start

_log = get_logger("block_store_encrypted")


def _passphrase() -> str | None:
    """The one read of the passphrase for every reader: stripped at both ends, empty is unset."""
    return os.environ.get("MIND_MEM_ENCRYPTION_PASSPHRASE", "").strip() or None


# ---------------------------------------------------------------------------
# EncryptedBlockStore — transparent-decrypt read path
# ---------------------------------------------------------------------------


class EncryptedBlockStore(InnerCreateMixin):
    """BlockStore wrapper that transparently decrypts files at read.

    Implements the whole :class:`~mind_mem.block_store.BlockStore`
    surface — read, write, snapshot and lock — by delegating to an inner
    store with the key at hand in the calls that need plaintext. The write and snapshot halves are not optional
    decoration: ``get_block_store`` hands this object to the apply
    engine, which takes a ``snapshot()`` before applying a proposal and
    calls ``write_block()`` inside it, so a wrapper that implements only
    the read half raises ``AttributeError`` mid-transaction while the
    factory's ``cast(BlockStore, ...)`` asserts it cannot.

    **Read.** Every file path returned by the inner store is
    intercepted: if the file's leading bytes match the encryption magic
    header, the ciphertext is decrypted into a temp plaintext that the
    parser consumes, and the temp is deleted immediately after parse.
    Plain (unencrypted) files pass through unchanged — the wrapper is
    safe to deploy against a partially-migrated workspace. A file that
    carries the header and does not decrypt raises
    :class:`~mind_mem.block_store.BlockStoreError`; it is never reported
    as a file that happens to hold no blocks.

    **Write.** ``write_block`` / ``delete_block`` need the inner store's
    read-modify-write to see Markdown: it opens the sealed target in
    memory with the key of this store and writes it back sealed. See
    :meth:`_keyed_target` for which files end up encrypted.

    **Snapshot / lock.** ``snapshot`` / ``restore`` / ``diff`` / ``lock``
    are byte- or path-level: they never parse block text, so they
    delegate untouched and a snapshot of an encrypted corpus stays
    encrypted.
    """

    def __init__(self, workspace: str, *, passphrase: str, inner: BlockStore | None = None, key_root: str | None = None) -> None:
        if not passphrase:
            raise ValueError("EncryptedBlockStore requires a non-empty passphrase")
        self._workspace = workspace
        self._passphrase = passphrase
        self._inner = with_sealed_reader(inner or MarkdownBlockStore(workspace), self)

        # Lazy import: a workload that never decrypts skips the hashlib startup cost. A sub-root (a namespace
        # folder, a preview sandbox) uses the keys of its workspace root (*key_root*): no salt is made under it.
        from .encryption import EncryptionManager

        self._root = key_root or workspace
        self._opened = self._state = settled(self._root)  # before the key is read: see mind_mem.restore_watch
        self._em = EncryptionManager(self._root, passphrase)

    def beside(self, path: str) -> EncryptedBlockStore:
        """The store of the namespace folder *path* with the key that this store holds: no new derivation."""
        other = copy.copy(self)
        other._workspace, other._inner = path, with_sealed_reader(MarkdownBlockStore(path), other)
        return other

    # ------------------------------------------------------------------
    # BlockStore protocol
    # ------------------------------------------------------------------

    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        for fpath in self.list_blocks():
            parsed = self._parse_maybe_encrypted(fpath)
            if active_only:
                parsed = get_active(parsed)
            blocks.extend(parsed)
        return blocks

    def get_by_id(self, block_id: str) -> Optional[dict[str, Any]]:
        return next(filter(None, (self._block_in(fpath, block_id) for fpath in self.list_blocks())), None)

    def _block_in(self, fpath: str, block_id: str) -> dict[str, Any] | None:
        from .sealed_ids import absent

        return None if absent(self._em, fpath, block_id) else get_by_id(self._parse_maybe_encrypted(fpath), block_id)

    def search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        q = query.lower()
        matches: list[dict[str, Any]] = []
        for block in self.get_all():
            text = " ".join(str(v) for v in block.values()).lower()
            if q in text:
                matches.append(block)
                if len(matches) >= limit:
                    break
        return matches

    def list_blocks(self) -> list[str]:
        """The paths that the underlying store lists, while no restore moves them (:mod:`mind_mem.restore_watch`)."""
        if (state := settled(self._root)) != self._state:
            self.invalidate_cache()
            self._state = state
        paths = self._inner.list_blocks()
        refuse_if_restored(self._root, state)
        return paths

    def list_files(self) -> list[str]:
        """Deprecated alias for :meth:`list_blocks` — removed in v4.0."""
        import warnings

        warnings.warn(
            "BlockStore.list_files() is deprecated; use list_blocks() instead. The alias will be removed in v4.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.list_blocks()

    # ------------------------------------------------------------------
    # Write surface — unseal, delegate, re-seal
    # ------------------------------------------------------------------

    @undo_landing_on_error
    def write_block(self, block: dict[str, Any]) -> str:
        """Persist or replace a block, leaving its file as it found it.

        The inner store reads the target with the key of this store and writes it back sealed when it was sealed:
        see :meth:`_keyed_target`.

        Raises:
            UngatedWriteError: no governance admission is open for this
                block (:mod:`mind_mem.admission`).
            ValueError: block is missing ``_id``, or the inner store
                rejects it (unknown prefix, malformed id).
        """
        block_id = block.get("_id")
        if not block_id:
            raise ValueError("block is missing '_id'; cannot write")
        # Enforced here as well as on the inner store: this wrapper is a BlockStore in its own right, so a caller holding
        # only the encrypted store must not get a laxer write surface than one holding the plain store. It runs before the
        # file is looked at.
        require_admission(str(block_id), status=block.get("Status"), provenance=extract_provenance(block))
        with self._keyed_target(str(block_id)):
            return self._inner.write_block(block)

    def delete_block(self, block_id: str) -> bool:
        """Remove a block, leaving its file as it found it.

        The file is opened and written back in memory, as in
        :meth:`write_block`. The removed text goes to the journal of
        deletions (:mod:`mind_mem.deletion_journal`), sealed when the
        file was sealed.

        The admission check runs before the key is taken, as in
        :meth:`write_block`. This wrapper opens no scope of its own and
        records no removal: the inner store does both, so a delete
        leaves exactly one chain record however it was reached.
        """
        require_delete_admission(str(block_id))
        with self._keyed_target(str(block_id)):
            return self._inner.delete_block(block_id)

    # ------------------------------------------------------------------
    # Snapshot surface — byte-level, delegated untouched
    # ------------------------------------------------------------------

    def snapshot(
        self,
        snap_dir: str | None = None,
        *,
        snap_id: str | None = None,
        files_touched: list[str] | None = None,
    ) -> dict[str, Any]:
        """Create a point-in-time snapshot. Returns the manifest dict.

        Delegated verbatim: the inner store copies file bytes and never
        parses them, so an encrypted corpus is snapshotted as ciphertext
        and restored byte-identically. The snapshot needs no separate
        protection because it never holds plaintext the corpus did not.
        """
        with key_check.sealing(self._em):  # no rotation runs while the sealed bytes are copied: they open under one key
            return self._inner.snapshot(snap_dir, snap_id=snap_id, files_touched=files_touched)

    def restore(self, snap_dir: str | None = None, *, snap_id: str | None = None) -> None:
        """Restore the workspace from a snapshot directory (see :meth:`snapshot`).

        Enforced here as well as on the inner store, for the same reason
        :meth:`write_block` and :meth:`delete_block` enforce it: this
        wrapper is a ``BlockStore`` in its own right, so a caller holding
        only the encrypted store must not get a laxer mutation surface
        than one holding the plain store. It opens no scope of its own —
        the sanctioned caller does, and the inner store checks the same
        receipt, so a restore leaves exactly one chain record however it
        was reached.

        Raises:
            UngatedRestoreError: No RESTORE admission is open.
        """
        require_restore_admission(snap_dir if snap_dir is not None else str(snap_id))
        with key_check.sealing(self._em):  # the rotation lock first, then the inner store's file locks
            key_check.refuse(self._em)
            self._inner.restore(snap_dir, snap_id=snap_id)

    def diff(self, snap_dir: str | None = None, *, snap_id: str | None = None) -> list[str]:
        """Per-file diff vs. a snapshot — a SHA-256 compare of raw bytes.

        Ciphertext against ciphertext, which is sound but conservative:
        the envelope carries a fresh random nonce per encryption, so a
        file rewritten with identical plaintext reads as changed. The
        error is one-sided — a real change is never reported as
        unchanged — which is the direction a rollback needs.
        """
        return self._inner.diff(snap_dir, snap_id=snap_id)

    # ------------------------------------------------------------------
    # Lock / cache surface
    # ------------------------------------------------------------------

    def lock(self, *, blocking: bool = True, timeout: float = 30.0) -> Any:
        """Acquire the inner store's exclusive workspace-wide lock.

        Path-level, so nothing here needs decrypting. Note this is the
        lock a caller must take to serialize a whole read-modify-write
        against another process — :meth:`write_block` cannot take it
        internally without deadlocking a caller that already holds it.
        """
        return self._inner.lock(blocking=blocking, timeout=timeout)

    def invalidate_cache(self) -> None:
        """Clear the inner store's file-discovery cache, when it has one (only the filesystem-backed stores do)."""
        invalidate = getattr(self._inner, "invalidate_cache", None)
        if callable(invalidate):
            invalidate()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @contextmanager
    def _keyed_target(self, block_id: str) -> Iterator[None]:
        """Hold the key for the canonical file of *block_id* for one write. The file is never plain on disk in between.

        The inner store reads a sealed file with that key and writes it back sealed, through a temp file that is sealed
        too (:mod:`mind_mem.sealed_text`). A process that stops at any point leaves the old sealed file or the new one,
        and a reader in another process never sees plain text. Up to 5.0.4 the file was opened on disk for the call.

        Which files are sealed afterwards:

        * already ciphertext: it stays sealed;
        * present with plain content: it stays plain. A workspace mid-rollout keeps whatever the operator has not
          migrated; :func:`encrypt_workspace` is the one-shot that brings it over;
        * absent, or present but zero-length: this store makes the file's content, so it follows the corpus around it:
          born sealed in a migrated workspace, born plain in one that has no ciphertext yet (:meth:`_corpus_is_sealed`).
          Zero-length counts as absent: ``delete_block`` can empty a file, and reading the empty result as "plaintext
          the operator chose" would drop that file out of the sealed set on its next write.

        The rotation lock is held for the whole call and is taken first, so whether the file is sealed is read under it:
        a second writer, a seal run or a rotation never changes the answer in between.
        """
        target = _resolve_block_file(self._workspace, block_id)
        if target is None:
            # Unmapped prefix: the inner store refuses the write (or reports "not found" for a delete).
            yield
            return
        with key_check.sealing(self._em):
            had_content = os.path.isfile(target) and os.path.getsize(target) > 0
            sealed = self._em.is_encrypted(target) if had_content else self._corpus_is_sealed()  # the corpus probe: create path only
            if sealed:
                key_check.refuse(self._em)  # before the file is read or written: a refusal writes nothing
            with key_held(self._em, [target], birth=target) if sealed else nullcontext():
                yield

    def _corpus_is_sealed(self) -> bool:
        """True when any block file the inner store manages is ciphertext.

        The question a create-path write has to answer: is this workspace migrated? A file that went away has no
        vote. A file whose open stays refused raises: "not sealed" would write the new file in plaintext.
        """
        from .encryption import _MAGIC, has_magic

        for fpath in self.list_blocks():
            try:
                with open_bytes(fpath) as fh:
                    if has_magic(fh.read(len(_MAGIC))):
                        return True
            except FileNotFoundError:
                continue
        return False

    def _parse_maybe_encrypted(self, fpath: str) -> list[dict[str, Any]]:
        """Parse *fpath*, transparently decrypting on the fly.

        One open: a plain file gives the ``parse_file`` blocks of the bytes read. Ciphertext is
        decrypted and parsed in memory: no plaintext copy touches the disk.
        """
        from .block_parser import parse_bytes
        from .encryption import _ENVELOPE_SIZE, _MAX_PAYLOAD_BYTES, has_magic
        from .sealed_index import read_bytes

        try:
            data = read_bytes(fpath)  # one open: the bytes looked at are the bytes parsed or decrypted
        except FileNotFoundError:
            # Raced with a delete between list_blocks and here — the file
            # genuinely holds no blocks. Any other OSError (permissions,
            # I/O) propagates: a file we cannot read is not a file with
            # nothing in it. A restore that moved it aside refuses.
            refuse_if_restored(self._root, self._state)
            return []
        refuse_if_restored(self._root, self._state)
        if not has_magic(data):
            return parse_bytes(data, fpath)
        try:
            if len(data) > _MAX_PAYLOAD_BYTES + _ENVELOPE_SIZE:
                raise ValueError(f"{len(data)} bytes exceeds the {_MAX_PAYLOAD_BYTES + _ENVELOPE_SIZE} byte cap")
            plaintext = self._em.decrypt(data)
        except (OSError, ValueError) as exc:
            # Never report an unreadable file as an empty one. A wrong or
            # rotated passphrase fails the MAC check here; swallowing it
            # made the whole corpus look empty, which reads to every
            # consumer (recall, scan, governance, export) as "there is nothing here" instead of "you cannot read this" — and a
            # governance pass over a corpus it believes is empty is far worse than one that refuses to run.
            #
            # The refusal deliberately does not subclass ValueError: the corpus walk skips a single
            # unreadable file on OSError/ValueError, and a passphrase failure is the whole workspace.
            refuse_if_restored(self._root, self._opened)  # the key is the one of before: not a damaged file
            _log.error("encrypted_read_failed", path=fpath, error=str(exc))
            raise StoreRefused(
                f"cannot decrypt {os.path.basename(fpath)!r}: {exc}. The workspace passphrase "
                "(MIND_MEM_ENCRYPTION_PASSPHRASE) may be wrong or rotated, or the file may be corrupt.",
                cause="decrypt_failed",
                workspace=self._workspace,
            ) from exc

        return parse_bytes(plaintext, fpath)  # decoded as parse_file reads a file, so the blocks are the same


# ---------------------------------------------------------------------------
# Factory + migration
# ---------------------------------------------------------------------------


def start_encrypted_store(workspace: str, passphrase: str | None, *, key_root: str | None = None) -> BlockStore:
    """The encrypted store of *workspace*, never a plain store in its place. Raises :class:`BlockStoreError` (never
    ``ValueError``: the walk skips one file on it) naming the cause and the workspace (*key_root* of a sub-root), never the passphrase."""
    owner = key_root or workspace
    if not passphrase:
        need = "requires the MIND_MEM_ENCRYPTION_PASSPHRASE environment variable to be set"
        raise StoreRefused(f"the encrypted store of {owner!r} {need}", cause="passphrase_missing", workspace=owner)
    try:
        return cast(BlockStore, EncryptedBlockStore(workspace, passphrase=passphrase, key_root=key_root))  # duck-types the Protocol
    except Exception as exc:
        detail = f"{type(exc).__name__}: {str(exc).replace(passphrase, '<passphrase>')}"
        _log.error("encrypted_block_store_start_failed", workspace=owner, error=detail)
        message = f"the encrypted store of {owner!r} cannot start ({detail}); the plain store is not opened"
        raise StoreRefused(message, cause=cause_of_start(exc), workspace=owner) from exc


def get_block_store(workspace: str) -> BlockStore:
    """The local store of *workspace* by the one start of :mod:`mind_mem.storage`: the encrypted store when encryption is
    selected (the passphrase, or the ``encrypted`` backend), else the plain store. A failed start raises ``BlockStoreError``."""
    from .storage import _local_store
    from .storage.corpus_files import start_backend

    return _local_store(workspace, start_backend(workspace))


def encrypt_workspace(workspace: str) -> dict[str, int]:
    """One-shot migration — encrypt every Markdown file in the corpus.

    Idempotent: files already prefixed with the magic header are
    skipped. Empty files are skipped (see EncryptionManager for the
    rationale). Returns a summary dict for the caller to print.

    Requires ``MIND_MEM_ENCRYPTION_PASSPHRASE`` in the environment
    (raises :class:`RuntimeError` otherwise).
    """
    passphrase = _passphrase()
    if not passphrase:
        raise RuntimeError("encrypt_workspace requires MIND_MEM_ENCRYPTION_PASSPHRASE")

    from .encryption import EncryptionManager
    from .sealed_purge import seal_workspace

    # Each file's derived rows go first, then the file is sealed; a last pass covers files that are already sealed.
    return seal_workspace(workspace, EncryptionManager(workspace, passphrase))


__all__ = ["EncryptedBlockStore", "get_block_store", "start_encrypted_store", "encrypt_workspace"]
