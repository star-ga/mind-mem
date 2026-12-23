"""Where a workspace may make its first salt: never in a folder inside another workspace.

A folder with no ``mind-mem.json`` of its own, inside a workspace (its config or its key folder above), is a folder
of that workspace. A NEW salt there would seal files under a key that the workspace does not know, so it is refused
before any folder is made. A salt that exists there (5.0.4 and older made such folders) is never touched, and still
opens its files.
"""

from __future__ import annotations

import os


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


_SKIP = {".git", ".mind-mem-index", "node_modules", "__pycache__"}


def second_key_folders(workspace: str) -> dict[str, list[dict[str, object]]]:
    """For ``mm doctor``: each key folder below *workspace* that an older version made in a folder without a config.

    Each entry names the folder and counts the sealed files under it that only that key opens (two salts never give one
    key, so a file that it opens is one that the workspace key does not). With no passphrase the count is of the sealed
    files there, and ``checked`` is False. Nothing is changed or
    deleted: the files may hold the only copy of what they say.
    """
    from .encryption import EncryptionManager, has_magic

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
    entries: list[dict[str, object]] = []
    for folder in found:
        second = EncryptionManager(folder, passphrase) if passphrase else None
        only = 0
        for here, dirs, files in os.walk(folder):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP and d != ".mind-mem-keys")
            for name in sorted(files):
                with open(os.path.join(here, name), "rb") as handle:
                    data = handle.read()
                if not has_magic(data[:6]):
                    continue
                if second is None:
                    only += 1
                elif _opens(second, data):
                    only += 1
        rel = os.path.relpath(folder, root)
        entries.append(
            {
                "folder": rel,
                "note": f"a second key folder in {rel}, made by an older version",
                "files_only_it_opens": only,
                "checked": second is not None,
            }
        )
    return {"second_key_folders": entries}


def _opens(manager: object, data: bytes) -> bool:
    try:
        manager.decrypt(data)  # type: ignore[attr-defined]
    except Exception:  # a MAC or format failure: this key does not open it
        return False
    return True
