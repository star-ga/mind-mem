# Copyright 2026 STARGA, Inc.
"""The one reader of ``mind-mem-acl.json``: absent, valid or invalid.

:class:`~mind_mem.namespaces.NamespaceManager` and
:func:`~mind_mem.read_authz.namespace_acl_configured` both call
:func:`load_acl_file`, so the two cannot disagree about a file again.

An ACL file that exists but cannot be read, parsed or validated is INVALID.
INVALID is not "no ACL": a bound caller gets the policy of an unmatched
principal under ``default_policy: deny`` (no read, no write, no namespace),
and the workspace counts as configured. One bad entry makes the whole file
invalid, because a skipped entry would let its agent take the ``*`` grant.
"""

from __future__ import annotations

import enum
import errno
import json
import os
import secrets
import stat
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol

ACL_FILENAME = "mind-mem-acl.json"

#: The ACL of a workspace with no file. Read-only at every level: :func:`default_acl` gives a mutable copy.
DEFAULT_ACL: Mapping[str, Any] = MappingProxyType(
    {
        "default_policy": "read",
        "agents": MappingProxyType({"*": MappingProxyType({"namespaces": ("shared",), "write": (), "read": ("shared",)})}),
    }
)

#: What an INVALID file grants a bound caller: nothing. Read-only, like :data:`DEFAULT_ACL`.
DENY_ALL_ACL: Mapping[str, Any] = MappingProxyType({"default_policy": "deny", "agents": MappingProxyType({})})

#: Create mode before the umask: owner read and write only; the umask can only narrow it.
_CREATE_MODE = 0o600
_TMP_ATTEMPTS = 16

_POLICIES = ("read", "deny")
_POLICY_LISTS = ("namespaces", "write", "read")


class AclState(enum.Enum):
    ABSENT = "absent"
    VALID = "valid"
    INVALID = "invalid"


@dataclass(frozen=True)
class AclLoad:
    """One read of the ACL file. ``acl`` is always a fresh object the caller may keep."""

    state: AclState
    acl: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def default_acl() -> dict[str, Any]:
    """A fresh, mutable copy of :data:`DEFAULT_ACL` that shares no object with it."""
    fresh: dict[str, Any] = _thaw(DEFAULT_ACL)
    return fresh


def acl_path(workspace: str) -> str:
    return os.path.join(workspace, ACL_FILENAME)


def _present(path: str) -> bool:
    """True when anything (file, directory, dangling link) occupies *path*.

    Only "no such entry" is absence; any other stat failure is presence that
    could not be inspected, so the caller fails closed.
    """
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except (OSError, ValueError):
        # ValueError: a path with a NUL byte cannot be inspected, so fail closed.
        return True
    return True


def _is_str_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def validation_error(acl: object) -> str:
    """Why *acl* is not a usable ACL object, ``""`` when it is."""
    if not isinstance(acl, dict):
        return "top value is not an object"
    if "default_policy" in acl and acl["default_policy"] not in _POLICIES:
        return "default_policy is not 'read' or 'deny'"
    agents = acl.get("agents", {})
    if not isinstance(agents, dict):
        return "agents is not an object"
    for policy in agents.values():
        if not isinstance(policy, dict):
            return "an agent policy is not an object"
        for key in _POLICY_LISTS:
            if key in policy and not _is_str_list(policy[key]):
                return f"an agent policy field {key!r} is not a list of strings"
    return ""


def _open_regular(path: str, flags: int) -> int:
    """Open *path* with no wait on a pipe, then refuse a pipe, socket or device (``open`` itself refuses a directory)."""
    fd = os.open(path, flags | getattr(os, "O_NONBLOCK", 0))
    mode = os.fstat(fd).st_mode
    if stat.S_ISREG(mode) or stat.S_ISDIR(mode):
        return fd
    os.close(fd)
    raise OSError(errno.EINVAL, "not a regular file", path)


def load_acl_file(workspace: str) -> AclLoad:
    """Read the workspace ACL file once. Never raises."""
    path = acl_path(workspace)
    if not _present(path):
        return AclLoad(AclState.ABSENT, default_acl())
    try:
        with open(path, "r", encoding="utf-8", opener=_open_regular) as handle:
            acl = json.load(handle)
    except (OSError, ValueError, RecursionError) as exc:
        return AclLoad(AclState.INVALID, _thaw(DENY_ALL_ACL), f"unreadable: {type(exc).__name__}")
    reason = validation_error(acl)
    if reason:
        return AclLoad(AclState.INVALID, _thaw(DENY_ALL_ACL), reason)
    return AclLoad(AclState.VALID, acl)


def _create_exclusive(path: str, text: str, *, sync: bool = False) -> None:
    """Create *path* with *text* under the process umask; ``FileExistsError`` when anything occupies it."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), _CREATE_MODE)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)
        if sync:
            handle.flush()
            os.fsync(handle.fileno())


def _write_temp(workspace: str, text: str) -> str:
    """A complete, synced temp file next to the ACL path (mode from the umask, like the final file)."""
    for _ in range(_TMP_ATTEMPTS):
        tmp = os.path.join(workspace, f".mind-mem-acl-{secrets.token_hex(8)}.tmp")
        try:
            _create_exclusive(tmp, text, sync=True)
        except FileExistsError:
            continue
        except BaseException:
            if os.path.lexists(tmp):
                os.unlink(tmp)
            raise
        return tmp
    raise FileExistsError(errno.EEXIST, "no free temp name for the ACL file", workspace)


def create_acl_file(workspace: str, acl: dict[str, Any]) -> bool:
    """Write *acl* only when nothing occupies the ACL path. True when this call created it.

    The text goes to a temp file that is hard-linked into place: a reader never
    sees a torn (invalid) file, and an entry that another process creates after
    any check is kept, never replaced.
    """
    path = acl_path(workspace)
    if os.path.lexists(path):
        return False  # nothing to write, so a read-only root is no error; the link below settles a race
    text = json.dumps(acl, indent=2)
    tmp = _write_temp(workspace, text)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
                raise
            # shortcut: a file system with no hard links gets an exclusive create, which a reader can see half written.
            try:
                _create_exclusive(path, text)
            except FileExistsError:
                return False
    finally:
        os.unlink(tmp)
    return True


_logged_invalid: set[tuple[str, str, tuple[int, ...]]] = set()
_logged_invalid_lock = threading.Lock()
_LOGGED_INVALID_MAX = 1024


def _entry_signature(path: str) -> tuple[int, ...]:
    """What tells two contents at *path* apart without reading it: kind, inode, size, mtime."""
    try:
        st = os.lstat(path)
    except OSError as exc:
        return (-1, exc.errno or 0)
    except ValueError:
        return (-2, 0)
    return (st.st_mode, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def first_report_of_invalid(workspace: str, loaded: AclLoad) -> bool:
    """True once per distinct INVALID state of *workspace*: same entry, same reason reports once."""
    if loaded.state is not AclState.INVALID:
        return False
    path = acl_path(os.path.abspath(workspace))
    key = (path, loaded.reason, _entry_signature(path))
    with _logged_invalid_lock:
        if key in _logged_invalid:
            return False
        if len(_logged_invalid) >= _LOGGED_INVALID_MAX:
            _logged_invalid.clear()  # bounded: a long run with many states logs a state again, never grows
        _logged_invalid.add(key)
    return True


def acl_state(workspace: str) -> str:
    """``"absent"``, ``"valid"`` or ``"invalid"``: the value start notices carry."""
    return load_acl_file(workspace).state.value


def acl_configured(loaded: AclLoad) -> bool:
    """Does *loaded* declare per-agent restrictions? INVALID always does."""
    if loaded.state is not AclState.VALID:
        return loaded.state is AclState.INVALID
    return bool(loaded.acl.get("agents")) or loaded.acl.get("default_policy") == "deny"


class _WarningLogger(Protocol):
    def warning(self, event: str, **kw: Any) -> None: ...


#: Detail of the anonymous event when REST logs it. MCP HTTP passes its own (every call is refused there).
REST_ANONYMOUS_DETAIL = "a namespace ACL is configured and no authentication is; reads answer 403. Configure a token or API key."


def log_start_acl_events(
    workspace: str, logger: _WarningLogger, *, anonymous: bool, anonymous_detail: str = REST_ANONYMOUS_DETAIL
) -> tuple[str, ...]:
    """Log the ACL events a server logs once at start. Returns the event names."""
    loaded = load_acl_file(workspace)
    events: list[str] = []
    if loaded.state is AclState.INVALID:
        events.append("namespace_acl_invalid")
        logger.warning(
            events[-1], reason=loaded.reason, detail="every bound caller reads and writes nothing until the ACL file is repaired."
        )
    if anonymous and acl_configured(loaded):
        events.append("anonymous_local_reads_refused_under_namespace_acl")
        logger.warning(events[-1], detail=anonymous_detail)
    return tuple(events)
