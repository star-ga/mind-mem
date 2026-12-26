#!/usr/bin/env python3
"""mind-mem Encryption at Rest — optional authenticated encryption for blocks.

Provides transparent encryption/decryption for workspace files using
PBKDF2-derived keys from a user passphrase. Pure stdlib implementation
(hashlib + hmac, no external crypto libraries required).

Construction (NOT AES / NOT SQLCipher — do not represent it as such):
a 256-bit-keyed **HMAC-SHA256 counter-mode keystream cipher** XORed with the
plaintext, under an **encrypt-then-MAC** scheme with separate encryption and
authentication keys. The construction is sound (random per-message nonce,
constant-time MAC check), but it is a hand-rolled stream cipher, not a
NIST/AEAD primitive. Operators with FIPS/AES compliance requirements should
not rely on this module as "AES-256". NOTE: the FTS5/sqlite-vec recall index
is NOT encrypted — only the on-disk block files are; an attacker with
filesystem read access can recover indexed content from recall.db.

OPT-IN KMS ENVELOPE MODE (``v4.tenant_kms``, default OFF): when the operator
sets ``MIND_MEM_KMS_MASTER_KEY_B64``, enables the flag, and has the
``cryptography`` package installed, new ciphertexts are real AES-256-GCM
records under a per-tenant data key wrapped by that master key
(:mod:`mind_mem.tenant_kms`). That path IS an AEAD and may be described as
AES-256-GCM. The default path above is not, and must not be. Reads route on
the record header, so a workspace holding both formats opens both. There is
no automatic migration: existing files stay in the format they were written
in until they are re-encrypted.

Key management:
- Key derived from passphrase via PBKDF2-HMAC-SHA256 (600k iterations)
- Salt stored in workspace/.mind-mem-keys/salt (32 bytes), written atomically
- A salt file of the wrong length, or one missing over sealed content, is reported, never
  silently regenerated — regenerating it would make every existing ciphertext unreadable forever
- Key never written to disk
- Key rotation via re-encryption with new passphrase

Usage:
    from .encryption import EncryptionManager
    mgr = EncryptionManager(workspace, passphrase="my-secret")
    ciphertext = mgr.encrypt(b"sensitive data")
    plaintext = mgr.decrypt(ciphertext)
    mgr.encrypt_file("path/to/file.md")

Zero external deps — hashlib, hmac, os, struct, tempfile (all stdlib).
"""

from __future__ import annotations

import hashlib
import hmac
import os
import struct
import tempfile
from typing import TYPE_CHECKING, Literal

from .file_share import open_bytes, replace_file
from .key_guard import sealing
from .key_rotation import PENDING, end_a_stopped_one
from .key_service import MasterKeyUnusable, workspace_mode
from .mind_filelock import FileLock
from .observability import get_logger, metrics
from .salt_file import OTHER_START_WAIT, SALT_SIZE, load_or_make
from .sealed_presence import refuse_if_data_key_lost

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .tenant_kms import MasterKey

_log = get_logger("encryption")

# KDF parameters
_KDF_ITERATIONS = 600_000  # OWASP recommendation for PBKDF2-SHA256
_SALT_SIZE = SALT_SIZE
_KEY_SIZE = 32  # 256-bit key
_NONCE_SIZE = 16
_MAC_SIZE = 32  # HMAC-SHA256

# Hard cap on a single encrypt/decrypt payload. The keystream XOR is a
# pure-Python per-byte loop, so an unbounded input blocks the event loop /
# exhausts memory (DoS). 256 MiB is far above any real memory block while
# still bounding worst-case work. Override only with eyes open.
_MAX_PAYLOAD_BYTES = 256 * 1024 * 1024

# Envelope overhead on a ciphertext (MAGIC + NONCE + MAC), used to bound the
# on-disk ciphertext size against the plaintext cap.
_ENVELOPE_SIZE = 6 + _NONCE_SIZE + _MAC_SIZE  # _MAGIC is 6 bytes


def _reject_oversized_file(path: str, max_bytes: int) -> None:
    """Reject an oversized file BEFORE it is read into memory.

    The encrypt/decrypt caps protect the pure-Python XOR loop, but the file
    entry points ``read()`` the whole file first — a multi-GB file would
    buffer fully into RAM before the in-memory cap fires. A stat-size
    pre-check closes that gap. Missing/unstattable files fall through so the
    subsequent ``open()`` surfaces the real error.
    """
    try:
        size = os.path.getsize(path)
    except OSError:
        return
    if size > max_bytes:
        raise ValueError(f"file {path!r} ({size} bytes) exceeds {max_bytes} byte cap")


def _fsync_dir(directory: str) -> None:
    """Best-effort fsync of a directory so a rename inside it is durable.

    Not supported everywhere (Windows refuses to open a directory), hence
    best-effort: durability is an improvement on the rename, never a
    precondition for it.
    """
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:  # nosec B110 — directories are not openable on all platforms
        return
    try:
        os.fsync(dir_fd)
    except OSError:  # nosec B110 — best-effort durability
        pass
    finally:
        os.close(dir_fd)


def _write_key_material(path: str, data: bytes) -> None:
    """Write key material to ``path`` atomically and owner-only.

    The salt is the one piece of key material that cannot be recomputed from anything else, so it must never be
    observable in a half-written state: a torn write leaves a wrong-length salt that a later run cannot distinguish
    from deliberate corruption. Stage into a temp file in the same directory (``mkstemp`` creates it 0600), fsync
    it, then ``os.replace`` — atomic on POSIX and Windows — and fsync the directory so the rename itself survives a
    crash. Any failure removes the temp file and leaves the existing salt, if any, untouched.
    """
    directory = os.path.dirname(path) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".salt-", dir=directory)
    try:
        try:
            written = os.write(fd, data)
            # A short write is the exact failure this helper exists to
            # prevent — surface it instead of committing a truncated file.
            if written != len(data):
                raise OSError(f"short write to {tmp_path!r}: {written}/{len(data)} bytes")
            os.fsync(fd)
        finally:
            os.close(fd)
        replace_file(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:  # nosec B110 — temp file already gone
            pass
        raise
    _fsync_dir(directory)


def _replace_corpus_file(path: str, data: bytes) -> None:
    """Replace the corpus file *path* with *data* through a same-folder temp file and ``os.replace`` (caller holds its lock)."""
    fd, tmp_path = tempfile.mkstemp(prefix=".enc-", suffix=".tmp", dir=os.path.dirname(path) or ".")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        replace_file(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


# File header magic bytes
_MAGIC = b"MMENC1"  # mind-mem encrypted v1

# ---------------------------------------------------------------------------
# Opt-in KMS envelope mode (v4.tenant_kms)
# ---------------------------------------------------------------------------
#
# The default construction above is a keystream cipher, and the docstring says
# so. :mod:`mind_mem.tenant_kms` holds the product's only real AEAD (AES-256-GCM
# via ``cryptography``), and it was minting keys nobody used. This section is
# the substitution: with the flag on and a master key supplied, the at-rest
# path stops hand-rolling a cipher and uses AES-GCM under a KMS-wrapped data
# key instead. The KEK/DEK split is exactly the shape tenant_kms already
# implements — it is wired SINGLE-TENANT here (``tenant_id="default"``), so the
# multi-tenant surface arrives already exercised rather than untested.
#
# OFF BY DEFAULT, and off means off: :func:`_kms_envelope_cipher` returns
# ``None`` after a single ``os.environ`` lookup, so an install that never sets
# the env var performs no config read, no import of ``cryptography``, and no
# log line. Nothing about the default ciphertext changes.
_MAGIC_KMS = b"MMKMS1"  # mind-mem KMS envelope record v1

#: Every magic a mind-mem ciphertext can open with. Both are 6 bytes, so the
#: legacy offset arithmetic keyed on ``len(_MAGIC)`` is unaffected; the values
#: differ so a reader can ROUTE on the header. That matters because a workspace
#: which flips envelope mode on mid-life holds both kinds of record at once and
#: every one of them must keep opening.
_MAGICS: tuple[bytes, ...] = (_MAGIC, _MAGIC_KMS)

#: AES-GCM parameters for the envelope payload.
_KMS_NONCE_SIZE = 12  # NIST-recommended GCM nonce
_KMS_TAG_SIZE = 16
_KMS_RECORD_OVERHEAD = len(_MAGIC_KMS) + _KMS_NONCE_SIZE + _KMS_TAG_SIZE

#: Env var holding the operator's base64 KEK. Absent means envelope mode is
#: off, which is the default and the only state a stock install is ever in.
_KMS_MASTER_ENV = "MIND_MEM_KMS_MASTER_KEY_B64"

#: Single-tenant id for the workspace-scoped wiring. v4.0 multi-tenant flips
#: the encryption scope to one DEK per tenant; until a tenant identity exists
#: on the server surface there is exactly one, and naming it here keeps the
#: wire format and the on-disk blob identical to what multi-tenant will read.
_KMS_TENANT_ID = "default"

#: Wrapped-DEK blob, inside the existing 0700 ``.mind-mem-keys`` directory.
_KMS_DEK_FILE = "tenant-default.dek"


def has_magic(data: bytes) -> bool:
    """True when *data* opens with any mind-mem ciphertext magic.

    Every "is this file encrypted?" test must go through here rather than
    comparing against :data:`_MAGIC` alone: a bare ``_MAGIC`` comparison reads
    a KMS envelope record as PLAINTEXT, which would make ``encrypt_file``
    double-encrypt it and ``decrypt_file`` hand ciphertext back to the caller.
    """
    return any(data[: len(m)] == m for m in _MAGICS)


def _pbkdf2(passphrase: str, salt: bytes, iterations: int = _KDF_ITERATIONS) -> bytes:
    """Derive a key from passphrase using PBKDF2-HMAC-SHA256."""
    return hashlib.pbkdf2_hmac(
        "sha256",
        passphrase.encode("utf-8"),
        salt,
        iterations,
        dklen=_KEY_SIZE,
    )


def _keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    """Generate a keystream using HMAC-SHA256 in counter mode.

    Pure-Python counter-mode keystream with HMAC-SHA256 as the PRF (NOT
    AES). Each block is HMAC(key, nonce || counter); blocks are concatenated
    and truncated to ``length``.
    """
    stream = bytearray()
    counter = 0
    while len(stream) < length:
        block_input = nonce + struct.pack(">Q", counter)
        block = hmac.new(key, block_input, hashlib.sha256).digest()
        stream.extend(block)
        counter += 1
    return bytes(stream[:length])


def _xor_bytes(data: bytes, keystream: bytes) -> bytes:
    """XOR two byte sequences."""
    return bytes(a ^ b for a, b in zip(data, keystream))


def _derive_pair(passphrase: str, salt: bytes) -> tuple[bytes, bytes]:
    """The key of the MAC and the key of the stream, of *passphrase* under *salt*."""
    key = _pbkdf2(passphrase, salt)
    return hmac.new(key, b"authenticate", hashlib.sha256).digest(), hmac.new(key, b"encrypt", hashlib.sha256).digest()


def _seal_with(pair: tuple[bytes, bytes], plaintext: bytes) -> bytes:
    """Seal *plaintext* with the keys *pair*: encrypt-then-MAC, the MAC covers the nonce and the ciphertext."""
    if len(plaintext) > _MAX_PAYLOAD_BYTES:
        raise ValueError(f"plaintext exceeds {_MAX_PAYLOAD_BYTES} byte encrypt cap")
    nonce = os.urandom(_NONCE_SIZE)
    ciphertext = _xor_bytes(plaintext, _keystream(pair[1], nonce, len(plaintext)))
    return _MAGIC + nonce + ciphertext + hmac.new(pair[0], nonce + ciphertext, hashlib.sha256).digest()


def _open_with(pair: tuple[bytes, bytes], data: bytes) -> bytes | None:
    """What the sealed *data* holds, or ``None`` when its MAC is not one of the keys *pair* (compared in constant time)."""
    if data[: len(_MAGIC)] != _MAGIC or len(data) < len(_MAGIC) + _NONCE_SIZE + _MAC_SIZE:
        return None
    nonce, ciphertext = data[len(_MAGIC) : len(_MAGIC) + _NONCE_SIZE], data[len(_MAGIC) + _NONCE_SIZE : -_MAC_SIZE]
    if not hmac.compare_digest(data[-_MAC_SIZE:], hmac.new(pair[0], nonce + ciphertext, hashlib.sha256).digest()):
        return None
    return _xor_bytes(ciphertext, _keystream(pair[1], nonce, len(ciphertext)))


class _KmsEnvelopeCipher:
    """AES-256-GCM payload cipher under a KMS-wrapped per-tenant data key.

    Record layout: ``_MAGIC_KMS(6) | nonce(12) | ciphertext || tag``.

    The magic is passed as the AEAD's associated data, so a record whose
    header was rewritten to look like a legacy ``MMENC1`` file (or vice
    versa) fails authentication instead of decrypting to something.

    This is a real AEAD — one primitive doing confidentiality and integrity,
    not a keystream plus a bolted-on MAC. That distinction is the entire
    reason for the wiring, so it is stated here and not overstated anywhere
    else: the LEGACY path in this module remains an HMAC-SHA256 keystream
    under encrypt-then-MAC, and it is what a workspace gets unless an
    operator opts in.
    """

    __slots__ = ("_aead",)

    def __init__(self, dek: bytes) -> None:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: PLC0415

        self._aead = AESGCM(dek)

    def seal(self, plaintext: bytes) -> bytes:
        nonce = os.urandom(_KMS_NONCE_SIZE)
        return _MAGIC_KMS + nonce + self._aead.encrypt(nonce, plaintext, _MAGIC_KMS)

    def open(self, data: bytes) -> bytes:
        body = data[len(_MAGIC_KMS) :]
        if len(body) < _KMS_NONCE_SIZE + _KMS_TAG_SIZE:
            raise ValueError("KMS envelope record too short")
        nonce, ct = body[:_KMS_NONCE_SIZE], body[_KMS_NONCE_SIZE:]
        try:
            return bytes(self._aead.decrypt(nonce, ct, _MAGIC_KMS))
        except Exception as exc:
            # Surface as ValueError like every other failure in this module,
            # so callers keep one exception contract. InvalidTag carries no
            # message worth forwarding.
            raise ValueError("AES-GCM authentication failed — wrong data key or tampered ciphertext") from exc


def _load_or_mint_tenant_dek(master: "MasterKey", keys_dir: str) -> bytes:
    """Return the workspace's plaintext DEK, minting one on first use.

    A wrapped-DEK file that exists but does not unwrap is NEVER replaced, for
    the same reason ``_get_or_create_salt`` refuses to replace a damaged salt:
    minting a fresh DEK over it destroys every envelope ciphertext in the
    workspace *and* disguises the loss, since each later decrypt then reports
    authentication failure and points the operator at an attacker instead of
    at their own file. Fail closed and name the path so it can be restored.

    A file that is gone is the first use only when nothing in the workspace was sealed with a data key: else the start
    refuses (:class:`~mind_mem.sealed_presence.DataKeyMissing`), as it does for a salt that is gone.
    """
    from .tenant_kms import WrappedDEK, generate_tenant_dek, unwrap_tenant_dek  # noqa: PLC0415

    path = os.path.join(keys_dir, _KMS_DEK_FILE)

    def there() -> bytes | None:  # written whole, so it is read with no lock: the key folder can be read-only
        if not os.path.isfile(path):
            return None
        with open_bytes(path) as fh:
            blob = fh.read().decode("utf-8", "replace").strip()
        try:
            return unwrap_tenant_dek(master, WrappedDEK.from_b64(blob))
        except Exception as exc:
            _log.error("kms_tenant_dek_unwrap_failed", path=path)
            raise ValueError(
                f"wrapped data key {path!r} could not be unwrapped with the master key in "
                f"{_KMS_MASTER_ENV} ({exc}). Refusing to mint a replacement, which would make "
                "every already-encrypted file permanently unreadable. Restore the blob from "
                "backup, or supply the master key it was wrapped under."
            ) from exc

    if (held := there()) is not None:
        return held
    with FileLock(path, timeout=OTHER_START_WAIT):  # the look and the making stand under it, as for the salt
        if (held := there()) is not None:
            return held
        refuse_if_data_key_lost(os.path.dirname(keys_dir), path)
        dek, wrapped = generate_tenant_dek(master, _KMS_TENANT_ID)
        _write_key_material(path, wrapped.to_b64().encode("ascii"))
        _log.info("kms_tenant_dek_created", tenant_id=_KMS_TENANT_ID)
        return dek


def _kms_envelope_cipher(keys_dir: str) -> "_KmsEnvelopeCipher | None":
    """Build the opt-in KMS envelope cipher, or ``None`` for the legacy path.

    Three conditions, checked cheapest-first so a default install pays exactly
    one ``os.environ`` lookup and nothing else — no config stat, no JSON parse,
    no import, no log line:

    1. :data:`_KMS_MASTER_ENV` is set — the operator supplies the KEK;
    2. the ``v4.tenant_kms`` flag is on, in the config of this workspace or in the active one (quiet: OFF leaves no trace);
    3. ``cryptography`` is importable.

    Condition 3 failing is a clean degrade, not a crash: the workspace keeps
    using the legacy construction and gets a warning saying why. It is safe to
    degrade on the WRITE side precisely because reads route on the record
    magic — an envelope record written earlier still refuses to open under a
    build that lost the dependency, rather than being mis-read. A workspace
    that has a data key already does not degrade: a write to it refuses
    (:func:`mind_mem.key_guard.check`).

    A master key that is set and is not a usable key is a mistake and no
    choice: the start refuses (:class:`~mind_mem.key_service.MasterKeyUnusable`).
    """
    if not os.environ.get(_KMS_MASTER_ENV, "").strip():
        return None

    from .v4.feature_flags import is_enabled_quiet  # noqa: PLC0415

    if not (workspace_mode(keys_dir) or is_enabled_quiet("tenant_kms")):
        return None

    from .tenant_kms import create_master_key_from_env, require_production_crypto  # noqa: PLC0415

    try:
        require_production_crypto()
    except RuntimeError as exc:
        _log.warning("kms_envelope_unavailable", reason=str(exc))
        return None
    try:
        master = create_master_key_from_env(_KMS_MASTER_ENV)
    except (RuntimeError, ValueError) as exc:
        _log.error("kms_envelope_master_key_rejected", reason=str(exc))
        raise MasterKeyUnusable(
            f"the key service mode is on and the master key in {_KMS_MASTER_ENV} is not a usable key ({exc}): nothing is sealed in "
            "another way in its place. Set the right key, or turn v4.tenant_kms off"
        ) from exc

    return _KmsEnvelopeCipher(_load_or_mint_tenant_dek(master, keys_dir))


class EncryptionManager:
    """Optional encryption layer for mind-mem workspaces.

    Provides encrypt/decrypt operations with PBKDF2-derived keys.
    Thread-safe via FileLock on key material.

    When KMS envelope mode is opted into (see :func:`_kms_envelope_cipher`)
    new ciphertexts are AES-256-GCM records under a ``tenant_kms``-wrapped
    data key instead. Reads route on the record magic, so both formats keep
    opening from the same manager.
    """

    def __init__(self, workspace: str, passphrase: str) -> None:
        """Initialize with workspace and passphrase.

        Args:
            workspace: Workspace root path.
            passphrase: User passphrase for key derivation.

        Raises:
            ValueError: If passphrase is too short (< 8 chars), or the salt file has the wrong length or is missing.
        """
        if len(passphrase) < 8:
            raise ValueError("Passphrase must be at least 8 characters")

        self.workspace = os.path.realpath(workspace)
        self._keys_dir = os.path.join(self.workspace, ".mind-mem-keys")
        self._salt = self._get_or_create_salt()
        self._take_keys(passphrase, self._salt, _derive_pair(passphrase, self._salt))
        #: The keys of the other side of a rotation that stopped: each file opens with these or with the keys above.
        self._others: list[tuple[bytes, bytes]] = []
        end_a_stopped_one(self)

        # Opt-in KMS envelope provider. ``None`` — the default, and the only value a stock install ever sees — leaves
        # every byte of the path below untouched.
        self._kms: _KmsEnvelopeCipher | None = _kms_envelope_cipher(self._keys_dir)

    def _take_keys(self, passphrase: str, salt: bytes, pair: tuple[bytes, bytes]) -> None:
        self._passphrase, self._salt = passphrase, salt
        self._mac_key, self._enc_key = pair

    @property
    def _pair(self) -> tuple[bytes, bytes]:
        return self._mac_key, self._enc_key

    def _get_or_create_salt(self) -> bytes:
        """The workspace salt; a new one only when none exists and nothing in the workspace is sealed (see :mod:`mind_mem.salt_file`)."""
        return load_or_make(self.workspace, self._keys_dir)

    def encrypt(self, plaintext: bytes) -> bytes:
        """Encrypt data.

        Format: MAGIC(6) + NONCE(16) + CIPHERTEXT(N) + MAC(32) — an
        HMAC-SHA256 keystream under encrypt-then-MAC, not an AEAD.

        In KMS envelope mode (opt-in) the record is instead
        ``_MAGIC_KMS(6) + NONCE(12) + AES-256-GCM(ciphertext||tag)``.

        Args:
            plaintext: Data to encrypt.

        Returns:
            Encrypted bytes with nonce and MAC.
        """
        if len(plaintext) > _MAX_PAYLOAD_BYTES:
            raise ValueError(f"plaintext exceeds {_MAX_PAYLOAD_BYTES} byte encrypt cap")
        if self._kms is not None:
            return self._kms.seal(plaintext)
        return _seal_with(self._pair, plaintext)

    def _previous_keys(self) -> "tuple[bytes, bytes] | None":
        """(mac_key, enc_key) from the retained rotation salt, or None.

        Present only while a rotation is in flight or crashed partway. Read
        fresh each time rather than cached: a rotation completing in another
        process removes the file, and a stale cache would keep offering a key
        that should no longer decrypt anything.
        """
        path = os.path.join(self._keys_dir, "salt.previous")
        try:
            with open_bytes(path) as fh:
                salt = fh.read()
        except OSError:
            return None
        return _derive_pair(self._passphrase, salt) if len(salt) == _SALT_SIZE else None

    def decrypt(self, data: bytes) -> bytes:
        """Decrypt data.

        Args:
            data: Encrypted bytes (MAGIC + NONCE + CIPHERTEXT + MAC).

        Returns:
            Decrypted plaintext.

        Raises:
            ValueError: If data is malformed or MAC verification fails.
        """
        # Route on the header FIRST. A KMS envelope record is shorter than the
        # legacy minimum (34 bytes vs 54 for an empty payload), so the legacy
        # length guard below would reject a perfectly valid one as "too short".
        if data[: len(_MAGIC_KMS)] == _MAGIC_KMS:
            if len(data) > _MAX_PAYLOAD_BYTES + _KMS_RECORD_OVERHEAD:
                raise ValueError(f"ciphertext exceeds {_MAX_PAYLOAD_BYTES} byte decrypt cap")
            if self._kms is None:
                raise ValueError(
                    "this file is a KMS envelope record (MMKMS1) but envelope mode is not "
                    f"available here: set {_KMS_MASTER_ENV}, enable v4.tenant_kms in "
                    "mind-mem.json, and install 'cryptography'. Refusing to guess a key."
                )
            return self._kms.open(data)

        min_len = len(_MAGIC) + _NONCE_SIZE + _MAC_SIZE
        if len(data) < min_len:
            raise ValueError("Encrypted data too short")
        if len(data) > _MAX_PAYLOAD_BYTES + min_len:
            raise ValueError(f"ciphertext exceeds {_MAX_PAYLOAD_BYTES} byte decrypt cap")

        if data[: len(_MAGIC)] != _MAGIC:
            raise ValueError("Invalid encryption header (not mind-mem encrypted)")

        for pair in (self._pair, *self._others):
            if (opened := _open_with(pair, data)) is not None:
                return opened
        # Before declaring tampering, try the retained previous key. It exists only while a rotation of an earlier version
        # is in flight (or crashed partway), and it is exactly the case where a file legitimately carries the OLD key while
        # `salt` already names the new one. Reporting "data may be tampered" for a half-finished rotation sends the operator
        # hunting an attacker instead of re-running the rotation.
        previous = self._previous_keys()
        if previous is not None and (opened := _open_with(previous, data)) is not None:
            return opened
        if os.path.exists(os.path.join(self._keys_dir, PENDING)):
            raise ValueError(
                "MAC verification failed: a passphrase rotation of this workspace runs or stopped part way. Open the "
                "workspace with the new passphrase, which ends the rotation; no file is lost"
            )
        raise ValueError("MAC verification failed — data may be tampered")

    def opens(self, data: bytes) -> bool:
        """True when *data* is a record that the keys at hand open. Six letters at its start do not make it one."""
        try:
            self.decrypt(data)
        except ValueError:
            return False
        return True

    def encrypt_file(self, file_path: str) -> Literal["sealed", "was sealed", "empty"]:
        """Encrypt the file *file_path* in place (temp file and ``os.replace`` under its lock: a crash leaves either version).

        Returns:
            ``"sealed"``, ``"was sealed"`` for a file that is sealed and opens, or ``"empty"``: an empty file stays as it is.

        Raises:
            ValueError: the file starts as a sealed one and does not open, so nobody can say that it is sealed. It stays as it is.
        """
        resolved = os.path.realpath(file_path)
        with sealing(self, resolved):  # held-aware: inside an undo window that holds this lock it does not wait for it
            _reject_oversized_file(resolved, _MAX_PAYLOAD_BYTES + _ENVELOPE_SIZE)
            with open(resolved, "rb") as f:
                plaintext = f.read()

            # Nothing to do for empty files. Encrypting an empty
            # plaintext would write a header-only ciphertext whose
            # magic bytes mask the file as "already encrypted" on
            # the next call — permanently losing the ability to
            # reach the original zero-byte state.
            if not plaintext:
                return "empty"

            # Already encrypted, in EITHER record format: only when it opens. The header alone proves nothing.
            if has_magic(plaintext):
                if self.opens(plaintext):
                    return "was sealed"
                raise ValueError(
                    f"{os.path.basename(resolved)!r} starts as a sealed file and no key at hand opens it: it is a damaged sealed file, "
                    "one of another key, or a plain text that starts with these letters. Nothing was written"
                )

            _replace_corpus_file(resolved, self.encrypt(plaintext))

        _log.info("file_encrypted", path=file_path)
        metrics.inc("files_encrypted")
        return "sealed"

    def decrypt_file(self, file_path: str) -> bytes:
        """Return the plaintext of the file *file_path* without modifying it."""
        _reject_oversized_file(file_path, _MAX_PAYLOAD_BYTES + _ENVELOPE_SIZE)
        with open_bytes(file_path) as f:
            data = f.read()

        if not has_magic(data):
            return data  # Not encrypted, return as-is

        return self.decrypt(data)

    def decrypt_file_in_place(self, file_path: str) -> None:
        """Decrypt the file *file_path* in place (temp file and ``os.replace`` under its lock)."""
        resolved = os.path.realpath(file_path)
        with sealing(self, resolved):
            _reject_oversized_file(resolved, _MAX_PAYLOAD_BYTES + _ENVELOPE_SIZE)
            with open(resolved, "rb") as f:
                data = f.read()

            if not has_magic(data):
                return  # Not encrypted

            _replace_corpus_file(resolved, self.decrypt(data))

        _log.info("file_decrypted", path=file_path)
        metrics.inc("files_decrypted")

    def is_encrypted(self, file_path: str) -> bool:
        """Whether the file *file_path* starts with the mind-mem encryption header."""
        try:
            with open_bytes(file_path) as f:
                header = f.read(len(_MAGIC))
            return has_magic(header)
        except OSError:
            return False

    def rotate_key(self, new_passphrase: str, file_paths: list[str] | None = None) -> int:
        """Seal the sealed files of the workspace again under *new_passphrase* and a new salt; returns their number.

        Args:
            new_passphrase: The new passphrase.
            file_paths: Every sealed file of the workspace, and any other file to seal with them (one outside of the
                workspace too). ``None``: the sealed files that are there.

        No restore and no seal runs beside it (:func:`mind_mem.key_guard.exclusive`; ``KeysBusy`` when one does not end). A
        stop at any point loses no file: see :mod:`mind_mem.key_rotation`.

        Raises:
            ValueError: the new passphrase is too short, or has spaces at its ends, which every reader would remove.
            RuntimeError: a sealed file is not named, does not open or cannot be read: nothing was changed.
            mind_mem.key_rotation.RotationStopped: it stopped part way: open the workspace with the new passphrase.
        """
        if len(new_passphrase) < 8:
            raise ValueError("New passphrase must be at least 8 characters")
        if new_passphrase != new_passphrase.strip():
            raise ValueError("New passphrase has spaces at its ends, which every reader of the passphrase removes: nothing was written")

        # In envelope mode the passphrase is not what protects the payload —
        # the KMS-wrapped data key is. Phase 2 below re-encrypts with the
        # LEGACY keystream construction, so running this here would silently
        # downgrade every AES-GCM record to the hand-rolled cipher while
        # reporting a successful "key rotation". Refuse and name the real
        # rotation path instead of quietly weakening the workspace.
        if self._kms is not None:
            raise RuntimeError(
                "passphrase rotation is not the rotation for KMS envelope mode: it would "
                "rewrite AES-GCM records with the legacy keystream construction. Rotate the "
                "data key with mind_mem.tenant_kms.rotate_tenant_dek and re-encrypt under the "
                "new DEK, or turn v4.tenant_kms off before rotating the passphrase."
            )

        from .key_rotation import rotate

        return rotate(self, new_passphrase, file_paths)
