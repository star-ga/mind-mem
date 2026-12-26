#!/usr/bin/env python3
"""mind-mem Backup & Restore CLI. Zero external deps.

Provides:
- Full workspace backup (tar.gz or JSON export)
- Selective restore with conflict detection
- Git-friendly export (structured JSON, one block per line)
- WAL (write-ahead log) for crash-safe writes

Usage:
    python3 -m mind_mem.backup_restore backup workspace/ --output backup.tar.gz
    python3 -m mind_mem.backup_restore export workspace/ --output export.jsonl
    python3 -m mind_mem.backup_restore restore workspace/ --input backup.tar.gz
    python3 -m mind_mem.backup_restore wal-replay workspace/
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import secrets
import sys
import tarfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import datetime

from .acl_file import ACL_FILENAME
from .archive_limits import BoundedMember, check_free_space, open_archive
from .archive_members import ArchiveRefused, read_members
from .backup_digests import ABSENT, DigestingTar, check_digests
from .backup_keys import KeyRecorder, list_restored, names_of, not_held, what_it_holds
from .backup_members import LEDGER_ARCHIVE_PREFIX, block_ids_in_archive
from .backup_private import config_for_archive, open_owner_only
from .corpus_registry import BACKUP_DIRS, BACKUP_FILES, is_ledger_path, is_ledger_target, iter_ledger_paths
from .enums import IngestTier
from .file_share import replace_file
from .key_guard import KeysBusy, wait_for_the_keys
from .observability import get_logger, metrics
from .path_redact import public_cause
from .preimage import id_set_digest as _id_digest
from .private_files import make_dirs
from .restore_files import RestoreStopped, digest_in, is_the_same, restoring, write_file
from .restore_plan import RestorePlan, plan_restore
from .sealed_set import KEYS_DIR
from .storage.corpus_files import cli_door, start_reader
from .write_ahead_log import WAL  # noqa: F401  (moved; the WAL lives in write_ahead_log)

_log = get_logger("backup_restore")

#: Verb the recorded restore writes. Classified by
#: ``governance_gate._ACTION_MAP`` onto the EXISTING ``ROLLBACK`` evidence
#: action, so no enum member is added and a 5.0.1 reader parses it.
RESTORE_VERB = "RESTORE"


def _exclude_ledgers(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
    """``tar.add`` filter: drop any member whose name is a ledger path."""
    return None if is_ledger_path(tarinfo.name) else tarinfo


def _exclude_ledger_targets(tarinfo: tarfile.TarInfo, workspace: str) -> tarfile.TarInfo | None:
    """Backup filter that also drops symlink aliases of ledgers."""
    return None if is_ledger_target(workspace, tarinfo.name) else tarinfo


# --------------------------------------------------------------------------- Backup
# ---------------------------------------------------------------------------


def backup_workspace(workspace: str, output: str, *, allow_empty: bool = False, say: Callable[[str], None] | None = None) -> str:
    """Create a tar.gz backup of the workspace.

    Args:
        workspace: Path to workspace
        output: Output file path (.tar.gz)
        allow_empty: Permit an archive that captured nothing. Off by
            default: a workspace holding none of ``BACKUP_DIRS`` /
            ``BACKUP_FILES`` is almost always a mistyped path, and an
            empty archive is only discovered at restore time.
        say: Takes each line about the sealed files of the archive (see :func:`mind_mem.backup_keys.what_it_holds`) and
            about the passwords that are not in it.

    Returns:
        Path to created backup file

    Raises:
        FileNotFoundError: *workspace* is not a directory.
        ValueError: nothing matched and ``allow_empty`` is False, or a passphrase rotation ran meanwhile.

    The archive is written under a temporary name beside *output* and takes its place at the end, so a backup that fails
    leaves an older archive of that name as it was. Only its owner can read it. The passwords of the config are masked in it.

    The last member lists the sha256 of each file (:mod:`mind_mem.backup_digests`).

    A backup that holds a sealed file holds the key folder too, and a manifest that says so (see :mod:`mind_mem.backup_keys`).
    """
    start_reader(workspace)  # the archive reads every corpus file: a failed encrypted start refuses first
    ws = os.path.abspath(workspace)
    output = os.path.abspath(output)

    if not os.path.isdir(ws):
        raise FileNotFoundError(f"workspace is not a directory: {ws}")

    archived: list[str] = []
    #: Ledgers ride under :data:`LEDGER_ARCHIVE_PREFIX`, and deliberately do
    #: NOT count towards ``archived``: a directory holding nothing but a
    #: hash chain is still a workspace this backup captured no corpus from,
    #: and letting a ledger satisfy the non-empty guard would turn the
    #: mistyped-path check into a no-op.
    ledgers = iter_ledger_paths(ws)
    wait_for_the_keys(os.path.join(ws, KEYS_DIR))
    keys = KeyRecorder(ws)

    own: set[str] = set()

    def member(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        if os.path.realpath(os.path.join(ws, info.name)) in own:
            return None
        kept = _exclude_ledger_targets(info, ws)
        return kept and keys.saw(kept)

    masked: list[str] = []
    with _whole_file(output) as fresh, open(fresh, "xb", opener=open_owner_only) as out, DigestingTar.open(fileobj=out, mode="w:gz") as tar:
        own |= {os.path.realpath(fresh), os.path.realpath(output)}  # an output inside of the workspace is no part of itself
        for d in BACKUP_DIRS:
            path = os.path.join(ws, d)
            if os.path.isdir(path):
                tar.add(path, arcname=d, filter=member)
                archived.append(d)

        for f in BACKUP_FILES:
            path = os.path.join(ws, f)
            if os.path.isfile(path):
                body, names = config_for_archive(path)
                info = tar.gettarinfo(path, arcname=f)
                info.size = len(body)
                tar.addfile(info, io.BytesIO(body))
                masked += [f"{f}: {name}" for name in names]
                archived.append(f)

        for rel in ledgers:
            tar.add(os.path.join(ws, rel), arcname=f"{LEDGER_ARCHIVE_PREFIX}/{rel}")
        keys.finish(tar)
        tar.write_digests()
        if not archived and not allow_empty:
            _log.error("backup_empty", workspace=ws, output=output)
            expected = ", ".join([*BACKUP_DIRS, *BACKUP_FILES])
            raise ValueError(f"backup captured nothing from {ws} — no corpus directory or config file found (expected one of: {expected})")

    lines = what_it_holds(output) if keys.sealed else []
    if masked:
        lines.append(f"The passwords of the config are not in the archive, set them again after a restore: {', '.join(masked)}")
    if missing := not_held(ws):
        lines.append(
            f"WARNING: {len(missing)} sealed file(s) of the workspace are outside of its folders and not in the backup: {names_of(missing)}"
        )
    for line in lines:
        if line.startswith("WARNING"):
            _log.warning("backup_of_sealed_files", said=line)
        if say is not None:
            say(line)

    size = os.path.getsize(output)
    _log.info(
        "backup_created",
        output=output,
        size_bytes=size,
        members=len(archived),
        ledgers_relocated=len(ledgers),
        ledger_prefix=LEDGER_ARCHIVE_PREFIX,
    )
    metrics.inc("backups_created")
    return output


@contextmanager
def _whole_file(path: str) -> Iterator[str]:
    """A new name beside *path* for the body to write; it takes the place of *path* when the body ends, and is removed when it fails."""
    fresh = os.path.join(os.path.dirname(path), f".backup-{secrets.token_hex(8)}.tmp")
    try:
        yield fresh
        replace_file(fresh, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(fresh)
        raise


def export_jsonl(workspace: str, output: str) -> int:
    """Export all blocks as JSONL (one JSON object per line). Git-friendly.

    Args:
        workspace: Path to workspace
        output: Output file path (.jsonl)

    Returns:
        Number of blocks exported
    """
    read = start_reader(workspace)  # the store starts first: a failed encrypted start refuses before any read
    ws = os.path.abspath(workspace)
    count = 0

    corpus_files = {
        "decisions": "decisions/DECISIONS.md",
        "tasks": "tasks/TASKS.md",
        "projects": "entities/projects.md",
        "people": "entities/people.md",
        "tools": "entities/tools.md",
        "incidents": "entities/incidents.md",
        "contradictions": "intelligence/CONTRADICTIONS.md",
        "drift": "intelligence/DRIFT.md",
        "signals": "intelligence/SIGNALS.md",
    }

    with open(output, "w", encoding="utf-8", opener=open_owner_only) as out:
        for label, rel_path in corpus_files.items():
            path = os.path.join(ws, rel_path)
            if not os.path.isfile(path):
                continue
            try:
                blocks = read(path)
            except (OSError, UnicodeDecodeError, ValueError):
                continue
            for block in blocks:
                block["_source"] = label
                block["_file"] = rel_path
                out.write(json.dumps(block, default=str) + "\n")
                count += 1

    _log.info("export_complete", blocks=count, output=output)
    metrics.inc("blocks_exported", count)
    return count


#: See ``apply_engine._MAX_IDS_IN_RECORD`` — same reasoning, same cap.
_MAX_IDS_IN_RECORD = 500


def _live_block_ids(ws: str) -> list[str]:
    """Block ids in the workspace a restore is about to write over."""
    read = start_reader(ws)  # the store starts first: a failed encrypted start refuses before any read
    ids: list[str] = []
    seen: set[str] = set()
    for d in BACKUP_DIRS:
        root_dir = os.path.join(ws, d)
        if not os.path.isdir(root_dir):
            continue
        for dirpath, _dirnames, filenames in os.walk(root_dir):
            for name in sorted(filenames):
                if not name.endswith(".md"):
                    continue
                try:
                    blocks = read(os.path.join(dirpath, name))
                except (OSError, UnicodeDecodeError, ValueError):
                    continue
                for block in blocks:
                    bid = str(block.get("_id", "") or "")
                    if bid and bid not in seen:
                        seen.add(bid)
                        ids.append(bid)
    return ids


def restore_workspace(workspace: str, backup_path: str, force: bool = False) -> dict:
    """Restore a workspace from a tar.gz backup, inside a recorded scope.

    Two things this does that the pre-5.0.2 version did not.

    **It cannot rewind the audit chain.** A member whose destination is a
    ledger of record is refused, whatever the archive says. Archives written
    from 5.0.2 on hold no such member — the ledgers ride under
    :data:`LEDGER_ARCHIVE_PREFIX` — but archives already on disk do, and
    they are exactly the ones an operator reaches for in an emergency.
    Refusing on the reader side is what makes the older archives safe too.

    **It records itself.** The restore runs inside one
    ``admit_batch(action="RESTORE")`` scope naming the archive digest and
    the block ids it reinstates, so a whole-corpus overwrite is an event in
    the chain rather than an invisible one. The gate refusing means the
    restore does not run: an unrecordable restore is refused, not performed
    quietly.

    Args:
        workspace: Target workspace path
        backup_path: Path to .tar.gz backup
        force: Overwrite existing files without prompting

    Returns:
        Summary dict. ``refused_ledgers`` counts members refused because
        their destination was a ledger; ``ledger_archive`` counts the
        relocated copies left in the archive for the operator. ``digests``
        is ``verified``, or ``absent`` for an archive of an older release.

    **It never closes a sealed file.** Each sealed file of the archive is opened in memory first, before a store starts (see
    :mod:`mind_mem.restore_plan`), and no writer, apply or passphrase rotation runs beside it from there to the last write
    (:mod:`mind_mem.restore_files`). ``moved_aside`` names the folder that holds the present files when the archive has other
    keys; ``left_in_archive`` names the members that do not open, ``left_out`` the state of another workspace and key material
    that opens nothing: neither is ever written. ``closed_here`` names the sealed files of the workspace that no key opens.

    Raises:
        GovernanceBypassError: the gate refused; nothing was extracted.
        ArchiveRefused: a file is not the one that the backup wrote, sealed files would not open after the restore, two members
            are one file, or the archive expands to more than its size allows or than the disk has free; nothing was written.
        KeysBusy: a writer, an apply or a rotation did not end in time; nothing was written.
        RestoreStopped: it stopped after the present files moved aside; the text names their folder.
    """
    ws, backup_path = os.path.abspath(workspace), os.path.abspath(backup_path)
    with open(backup_path, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        with open_archive(handle) as tar:
            members = read_members(tar, ws)
            check_free_space(ws, members.write, force)
            with restoring(ws, members):
                plan = plan_restore(ws, tar, members, force)
                digests = check_digests(tar, members, plan.left)
                if digests == ABSENT:
                    _log.warning("restore_digests_absent", archive=os.path.basename(backup_path), reason="an older release wrote it")
                try:
                    return {**_restore(tar, plan, os.path.basename(backup_path), digest, force), "digests": digests}
                except Exception as exc:
                    if plan.aside is None:
                        raise
                    raise RestoreStopped(f"{public_cause(exc)}. The files that were here are in {plan.aside}") from exc


def _restore(tar: tarfile.TarFile, plan: RestorePlan, archive: str, archive_digest: str, force: bool) -> dict:
    """Carry out *plan* inside its recorded scope; *archive* is the base name of the backup file."""
    from .apply_engine import _LIVE_GOVERNANCE_FILES, _live_config_kept
    from .governance_gate import get_gate

    ws, members = plan.workspace, plan.members
    restored = skipped = 0
    conflicts: list[str] = []
    for name in members.refused_ledgers:
        _log.warning("restore_ledger_refused", member=name, reason="a restore may not overwrite a ledger of record")
    for name in members.blocked:
        _log.warning("tar_member_blocked", member=name, reason="path traversal, unsafe member type, or a name that no backup holds")
        metrics.inc("restore_workspace_blocked_members")
    blocked, refused_ledgers, ledger_archive = len(members.blocked), len(members.refused_ledgers), members.ledger_archive

    # The access list is configuration, as the config is: it stays as it is, or absent, in a workspace that has a config.
    live = (*_LIVE_GOVERNANCE_FILES, ACL_FILENAME)
    keep_no_acl = os.path.lexists(os.path.join(ws, _LIVE_GOVERNANCE_FILES[0])) and not os.path.lexists(os.path.join(ws, ACL_FILENAME))

    plan.put_keys_first(force)  # the keys of this workspace were lost and the archive has them: they are there before a store starts
    if not force:
        start_reader(ws)  # a failed encrypted start refuses before any write; with *force* the read of the live blocks starts it
    reinstated = block_ids_in_archive(tar, members.write)

    # A ``force`` restore overwrites the live corpus with the archive's
    # version, so anything live and absent from the archive dies here. Only
    # with ``force``: without it every conflicting member is skipped, so
    # nothing is withdrawn and claiming otherwise would be a false record.
    withdrawn = sorted(set(_live_block_ids(ws)) - set(reinstated)) if force else []
    block_ids = sorted(set(reinstated) | set(withdrawn))

    record = {
        "archive": archive,
        "archive_sha256": archive_digest,
        "reinstated_block_ids": sorted(reinstated),
        "withdrawn_block_ids": withdrawn,
    }

    with (
        get_gate(ws).admit_batch(
            action=RESTORE_VERB,
            batch_id=f"restore:{archive}",
            block_ids=block_ids,
            content=json.dumps(record, sort_keys=True, default=str),
            tier=IngestTier.RESTAMP,
            actor="backup_restore",
            target_file=archive,
            metadata={
                "door": "backup_restore.restore_workspace",
                "archive": archive,
                "archive_sha256": archive_digest,
                "reinstated_count": len(reinstated),
                "reinstated_digest": _id_digest(reinstated),
                "withdrawn_count": len(withdrawn),
                "withdrawn_digest": _id_digest(withdrawn),
                "withdrawn_block_ids": withdrawn[:_MAX_IDS_IN_RECORD],
                "withdrawn_truncated": len(withdrawn) > _MAX_IDS_IN_RECORD,
                "force": bool(force),
            },
        ) as receipt,
        # A restore rewinds MEMORY, never configuration — the same rule restore_snapshot follows. BACKUP_FILES carries mind-mem.json, and
        # ``force`` used to write the archive's copy over the live, attested
        # one: every setting attested after the backup was silently undone, and the config fell out of step with its binding, so under
        # ``enforce`` this scope's own close record was refused as drift and every later governed write with it. ``fill_missing``: restoring
        # into a workspace with no config and no binding has nothing live to
        # protect, so the archive's config lands there as it always did.
        _live_config_kept(ws, fill_missing=True),
    ):
        plan.put_keys(force)
        written: list[str] = []
        same: list[str] = []
        kept: dict[str, str] = {}  # the sealed files of the archive that do not get their place back
        for member in members.write:
            dest = os.path.join(ws, member.name)
            if plan.skips(member.name):
                continue
            if member.name == ACL_FILENAME and keep_no_acl:
                _log.warning("restore_access_list_left_out", reason="the workspace has a config and no access list")
                skipped += 1
                continue
            if os.path.exists(dest) and (not force or member.name in live):  # the live config stays, see above
                skipped += 1
                if not force:
                    conflicts.append(member.name)
                if member in members.sealed:
                    if is_the_same(tar, member, dest):
                        same.append(dest)
                    else:
                        kept[member.name] = digest_in(tar, member)
                continue
            if member.isdir():
                make_dirs(dest)
            else:
                write_file(tar, member, plan)
                written.append(dest)
            restored += 1
        list_restored(ws, written, same, kept)

        admission = receipt.entry_id

    result: dict = {
        "restored": restored,
        "skipped": skipped,
        "blocked": blocked,
        "conflicts": conflicts,
        "refused_ledgers": refused_ledgers,
        "ledger_archive": ledger_archive,
        "admission": admission,
        "moved_aside": plan.aside,
        "left_in_archive": plan.left,
        "left_out": members.left_out,
        "closed_here": plan.closed_here,
    }
    _log.info(
        "restore_complete",
        restored=restored,
        skipped=skipped,
        blocked=blocked,
        conflicts=len(conflicts),
        refused_ledgers=refused_ledgers,
        ledger_archive=ledger_archive,
        admission=admission,
        moved_aside=plan.aside,
        left_in_archive=len(plan.left),
    )
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _is_archive(path: str) -> bool:
    """True when *path* opens as a backup archive."""
    try:
        with tarfile.open(path, "r:gz", tarinfo=BoundedMember):
            return True
    except ArchiveRefused:  # the restore says why
        return True
    except (OSError, EOFError, tarfile.TarError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="mind-mem Backup & Restore")
    sub = parser.add_subparsers(dest="command")

    # Backup
    bp = sub.add_parser("backup", help="Create workspace backup")
    bp.add_argument("workspace", help="Workspace path")
    bp.add_argument("--output", "-o", help="Output file (default: mind-mem-backup-<date>.tar.gz)")
    bp.add_argument(
        "--allow-empty",
        action="store_true",
        help="Write the archive even when the workspace holds nothing to back up (default: fail)",
    )

    # Export
    ep = sub.add_parser("export", help="Export blocks as JSONL")
    ep.add_argument("workspace", help="Workspace path")
    ep.add_argument("--output", "-o", help="Output file (default: mind-mem-export-<date>.jsonl)")

    # Restore
    rp = sub.add_parser("restore", help="Restore from backup")
    rp.add_argument("workspace", help="Target workspace path")
    rp.add_argument("--input", "-i", required=True, help="Backup file path")
    rp.add_argument("--force", action="store_true", help="Overwrite existing files")

    from .wal_resolve import add_commands, run_command

    add_commands(sub)  # wal-replay (under the apply locks), wal-status, wal-resolve, apply-undo

    args = parser.parse_args()
    # A failed start: ERROR, the cause and the workspace on stderr, exit 1. A restore reads the archive and the workspace before
    # any store starts, since it is what puts a lost key folder back: it starts the store itself. One with no archive to read
    # has nothing to put back, and starts the store here.
    with cli_door(None if args.command == "restore" and _is_archive(args.input) else args.workspace):
        if args.command == "backup":
            ws = os.path.abspath(args.workspace)
            output = args.output or f"mind-mem-backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}.tar.gz"
            said: list[str] = []
            try:
                path = backup_workspace(ws, output, allow_empty=args.allow_empty, say=said.append)
            except (FileNotFoundError, ValueError) as exc:
                print(f"Backup failed: {exc}")
                raise SystemExit(1) from exc
            with tarfile.open(path, "r:gz") as tar:
                members = len(tar.getnames())
            print(f"Backup created: {path} ({os.path.getsize(path)} bytes, {members} entr{'y' if members == 1 else 'ies'})")
            for line in said:
                print(line, file=sys.stderr if line.startswith("WARNING") else sys.stdout)

        elif args.command == "export":
            ws = os.path.abspath(args.workspace)
            output = args.output or f"mind-mem-export-{datetime.now().strftime('%Y%m%d-%H%M%S')}.jsonl"
            count = export_jsonl(ws, output)
            print(f"Exported {count} blocks → {output}")

        elif args.command == "restore":
            ws = os.path.abspath(args.workspace)
            try:
                result = restore_workspace(ws, args.input, args.force)
            except (tarfile.TarError, EOFError, FileNotFoundError, IsADirectoryError) as exc:
                print(f"Restore refused, nothing was written: {args.input} is no archive to read ({type(exc).__name__})", file=sys.stderr)
                raise SystemExit(1) from exc
            except (ArchiveRefused, KeysBusy) as exc:
                print(f"Restore refused, nothing was written: {exc}", file=sys.stderr)
                raise SystemExit(1) from exc
            except RestoreStopped as exc:
                print(f"Restore stopped: {exc}", file=sys.stderr)
                raise SystemExit(1) from exc
            print(f"Restored: {result['restored']} file(s)")
            if result["skipped"]:
                print(f"Skipped: {result['skipped']} (existing files)")
            if result["conflicts"]:
                print("Conflicts (use --force to overwrite):")
                for c in result["conflicts"][:10]:
                    print(f"  {c}")
            if result["moved_aside"]:
                print(f"The files that were here and do not open with the keys of the archive are in {result['moved_aside']}")
            if result["left_out"]:
                print(f"Left out (never restored from an archive): {names_of(result['left_out'])}")
            if result["closed_here"]:
                print(f"WARNING: no key at hand opens these files of the workspace: {names_of(result['closed_here'])}", file=sys.stderr)
            if result["left_in_archive"]:
                print(f"WARNING: {len(result['left_in_archive'])} sealed file(s) do not open and stay in the archive:", file=sys.stderr)
                for name in result["left_in_archive"]:
                    print(f"  {name}", file=sys.stderr)

        elif not run_command(args):
            parser.print_help()


if __name__ == "__main__":
    main()
