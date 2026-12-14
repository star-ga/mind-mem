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

import copy
import enum
import errno
import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any

ACL_FILENAME = "mind-mem-acl.json"

DEFAULT_ACL: dict[str, Any] = {
    "default_policy": "read",
    "agents": {"*": {"namespaces": ["shared"], "write": [], "read": ["shared"]}},
}

#: What an INVALID file grants a bound caller: nothing.
DENY_ALL_ACL: dict[str, Any] = {"default_policy": "deny", "agents": {}}

#: Mode of an ACL file that ``init`` creates: a server that runs under another account still reads it.
ACL_FILE_MODE = 0o644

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
    except OSError:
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


def load_acl_file(workspace: str) -> AclLoad:
    """Read the workspace ACL file once. Never raises."""
    path = acl_path(workspace)
    if not _present(path):
        return AclLoad(AclState.ABSENT, copy.deepcopy(DEFAULT_ACL))
    try:
        with open(path, "r", encoding="utf-8") as handle:
            acl = json.load(handle)
    except (OSError, ValueError, RecursionError) as exc:
        return AclLoad(AclState.INVALID, copy.deepcopy(DENY_ALL_ACL), f"unreadable: {type(exc).__name__}")
    reason = validation_error(acl)
    if reason:
        return AclLoad(AclState.INVALID, copy.deepcopy(DENY_ALL_ACL), reason)
    return AclLoad(AclState.VALID, acl)


def _create_exclusive(path: str, text: str) -> None:
    """Create *path* with *text*; ``FileExistsError`` when anything occupies it."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, ACL_FILE_MODE)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.chmod(path, ACL_FILE_MODE)  # the create mode passes through the umask


def create_acl_file(workspace: str, acl: dict[str, Any]) -> bool:
    """Write *acl* only when nothing occupies the ACL path. True when this call created it.

    The text goes to a temp file that is hard-linked into place: a reader never
    sees a torn (invalid) file, and an entry that another process creates after
    any check is kept, never replaced.
    """
    path = acl_path(workspace)
    text = json.dumps(acl, indent=2)
    fd, tmp = tempfile.mkstemp(prefix=".mind-mem-acl-", suffix=".tmp", dir=workspace)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, ACL_FILE_MODE)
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


def acl_state(workspace: str) -> str:
    """``"absent"``, ``"valid"`` or ``"invalid"``: the value start notices carry."""
    return load_acl_file(workspace).state.value


def acl_configured(loaded: AclLoad) -> bool:
    """Does *loaded* declare per-agent restrictions? INVALID always does."""
    if loaded.state is not AclState.VALID:
        return loaded.state is AclState.INVALID
    return bool(loaded.acl.get("agents")) or loaded.acl.get("default_policy") == "deny"


def log_start_acl_events(workspace: str, logger: Any, *, anonymous: bool) -> tuple[str, ...]:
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
        logger.warning(
            events[-1], detail="a namespace ACL is configured and no authentication is; reads answer 403. Configure a token or API key."
        )
    return tuple(events)
