"""Where a workspace may make its first salt: never in a folder inside another workspace.

A folder with no ``mind-mem.json`` of its own, inside a workspace (its config or its key folder above), is a folder
of that workspace. A NEW salt there would seal files under a key that the workspace does not know, so it is refused
before any folder is made. A salt that exists there (5.0.4 and older made such folders) is never touched, and still
opens its files.
"""

from __future__ import annotations

import os

from .aside import ASIDE_DIR


def refuse_second_salt(workspace: str, keys_dir: str) -> None:
    """Refuse a new salt in *workspace* when it lies inside another workspace and has no config of its own.

    Raises:
        StoreRefused: cause ``start_failed``; the text names the workspace that was meant.
    """
    if os.path.isfile(os.path.join(keys_dir, "salt")) or os.path.isfile(os.path.join(workspace, "mind-mem.json")):
        return
    meant = workspace_above(workspace)
    if meant is None:
        return
    from .storage.refusal import StoreRefused

    raise StoreRefused(
        f"{os.path.basename(workspace)!r} has no mind-mem.json and is inside the workspace {os.path.basename(meant)!r}: "
        "no second key is made there; run the command on that workspace; nothing was written",
        cause="start_failed",
        workspace=meant,
    )


def workspace_above(folder: str) -> str | None:
    """The nearest folder above *folder* with ``mind-mem.json`` or a key folder, or None."""
    child, up = os.path.realpath(folder), os.path.dirname(os.path.realpath(folder))
    while up != child:
        if os.path.isfile(os.path.join(up, "mind-mem.json")) or os.path.isdir(os.path.join(up, ".mind-mem-keys")):
            return up
        child, up = up, os.path.dirname(up)
    return None


_SKIP = {".git", ASIDE_DIR, ".mind-mem-index", "node_modules", "__pycache__"}


def second_key_folders(workspace: str) -> dict[str, list[dict[str, object]]]:
    """For ``mm doctor``: each key folder below *workspace* that an older version made in a folder without a config.

    Each entry names the folder and counts the sealed files under it that only that key opens (two salts never give one
    key, so a file that it opens is one that the workspace key does not). With no passphrase the count is of the sealed
    files there, and ``checked`` is False. Nothing is changed or
    deleted: the files may hold the only copy of what they say.
    """
    root = os.path.realpath(workspace)
    found = []
    for here, dirs, _files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP and d != ".mind-mem-keys")
        if (
            here != root
            and os.path.isfile(os.path.join(here, ".mind-mem-keys", "salt"))
            and not os.path.isfile(os.path.join(here, "mind-mem.json"))
        ):
            found.append(here)
    if not found:
        return {}
    passphrase = os.environ.get("MIND_MEM_ENCRYPTION_PASSPHRASE", "").strip()
    return {"second_key_folders": [_entry(root, folder, passphrase) for folder in found]}


def _entry(root: str, folder: str, passphrase: str) -> dict[str, object]:
    """One second key folder. A key that does not start, or a file that cannot be read, is named in ``why``, never fatal.

    ``why`` holds the class of the error and the name of the file, never the key, the passphrase or bytes of a file.
    """
    from .encryption import EncryptionManager, has_magic
    from .file_share import open_bytes

    rel = os.path.relpath(folder, root)
    second, why, only, unread = None, "", 0, 0
    if passphrase:
        try:
            second = EncryptionManager(folder, passphrase)
        except Exception as exc:  # a damaged salt, a short passphrase, a key service that does not answer
            why = f"{type(exc).__name__} at {os.path.join(rel, '.mind-mem-keys')}"
    for here, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP and d != ".mind-mem-keys")
        for name in sorted(files):
            try:
                with open_bytes(os.path.join(here, name)) as handle:
                    data = handle.read()
            except OSError as exc:  # gone since the walk, or held by another process: the count goes on
                unread += 1
                why = why or f"{type(exc).__name__} at {os.path.relpath(os.path.join(here, name), root)}"
                continue
            if has_magic(data[:6]) and (second is None or _opens(second, data)):
                only += 1
    entry: dict[str, object] = {
        "folder": rel,
        "note": f"a second key folder in {rel}, made by an older version",
        "files_only_it_opens": only,
        "checked": second is not None and not unread,
    }
    if why:
        entry["why"] = why
    if unread:
        entry["files_not_read"] = unread
    return entry


def _opens(manager: object, data: bytes) -> bool:
    try:
        manager.decrypt(data)  # type: ignore[attr-defined]
    except Exception:  # a MAC or format failure: this key does not open it
        return False
    return True


class SaltUnusable(Exception):
    """The salt or the data key of a key folder cannot be used to try its key: damaged, or unreadable. Never holds bytes."""


def try_key(folder: str, passphrase: str) -> object:
    """A key manager of *folder*'s existing keys that writes nothing: no salt, no data key, no check value, no folder.

    It only opens files (``decrypt``); the start of a real manager tightens the folder's mode and mints a missing salt.

    Raises:
        SaltUnusable: the salt has the wrong length, or it cannot be read; the text names the folder and the class.
    """
    import hashlib
    import hmac

    from . import encryption
    from .file_share import open_bytes

    keys = os.path.join(os.path.realpath(folder), ".mind-mem-keys")
    try:
        with open_bytes(os.path.join(keys, "salt")) as handle:
            salt = handle.read()
    except OSError as exc:
        raise SaltUnusable(f"the salt of {os.path.basename(folder)!r} cannot be read ({type(exc).__name__})") from None
    if len(salt) != encryption._SALT_SIZE:
        raise SaltUnusable(f"the salt of {os.path.basename(folder)!r} is damaged")
    manager = encryption.EncryptionManager.__new__(encryption.EncryptionManager)
    try:
        kms = encryption._kms_envelope_cipher(keys, make=False)
    except (OSError, ValueError) as exc:
        raise SaltUnusable(f"the data key of {os.path.basename(folder)!r} cannot be used ({type(exc).__name__})") from None
    key = encryption._pbkdf2(passphrase, salt)
    manager.__dict__.update(
        workspace=os.path.realpath(folder),
        _keys_dir=keys,
        _minted=False,
        _salt=salt,
        _passphrase=passphrase,
        _key=key,
        _enc_key=hmac.new(key, b"encrypt", hashlib.sha256).digest(),
        _mac_key=hmac.new(key, b"authenticate", hashlib.sha256).digest(),
        _kms=kms,
    )
    return manager
