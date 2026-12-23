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
import json
import os
import shutil
import sys
import tarfile
from collections.abc import Callable
from datetime import datetime

from .backup_keys import ArchiveRefused, KeyRecorder, plan_restore, what_it_holds
from .backup_members import LEDGER_ARCHIVE_PREFIX, block_ids_in_archive, is_safe_tar_member
from .corpus_registry import BACKUP_DIRS, is_ledger_path, is_ledger_target, iter_ledger_paths
from .enums import IngestTier
from .observability import get_logger, metrics
from .preimage import id_set_digest as _id_digest
from .sealed_text import sealed_by, write_text
from .storage.corpus_files import cli_door, pass_refusal, start_reader
from .write_ahead_log import WAL  # noqa: F401  (moved; the WAL lives in write_ahead_log)

_log = get_logger("backup_restore")

# BACKUP_DIRS imported from corpus_registry

BACKUP_FILES = ["mind-mem.json", "mind-mem-acl.json"]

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
        say: Takes each line about the sealed files of the archive (see :func:`mind_mem.backup_keys.what_it_holds`).

    Returns:
        Path to created backup file

    Raises:
        FileNotFoundError: *workspace* is not a directory.
        ValueError: nothing matched and ``allow_empty`` is False, or a passphrase rotation ran meanwhile.
            The partial archive is removed so it cannot be mistaken for a real backup.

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
    keys = KeyRecorder(ws)

    def member(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        kept = _exclude_ledger_targets(info, ws)
        return kept and keys.saw(kept)

    with tarfile.open(output, "w:gz") as tar:
        for d in BACKUP_DIRS:
            path = os.path.join(ws, d)
            if os.path.isdir(path):
                tar.add(path, arcname=d, filter=member)
                archived.append(d)

        for f in BACKUP_FILES:
            path = os.path.join(ws, f)
            if os.path.isfile(path):
                tar.add(path, arcname=f)
                archived.append(f)

        for rel in ledgers:
            tar.add(os.path.join(ws, rel), arcname=f"{LEDGER_ARCHIVE_PREFIX}/{rel}")
        try:
            keys.finish(tar)
        except ValueError:
            tar.close()
            os.unlink(output)
            raise

    if keys.sealed:
        os.chmod(output, 0o600)  # it holds key material, as the 0700 key folder does
        for line in what_it_holds(output):
            if line.startswith("WARNING"):
                _log.warning("backup_of_sealed_files", said=line)
            if say is not None:
                say(line)
    if not archived and not allow_empty:
        _log.error("backup_empty", workspace=ws, output=output)
        try:
            os.unlink(output)
        except OSError:  # nosec B110 — best effort; the raise below is the signal
            pass
        expected = ", ".join(list(BACKUP_DIRS) + BACKUP_FILES)
        raise ValueError(f"backup captured nothing from {ws} — no corpus directory or config file found (expected one of: {expected})")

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
    lines: list[str] = []
    key = None  # the key of a sealed source: the export is then sealed with it (see sealed_text.write_text)
    for label, rel_path in corpus_files.items():
        path = os.path.join(ws, rel_path)
        if not os.path.isfile(path):
            continue
        try:
            blocks, key = read(path), key or sealed_by(read, path)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            pass_refusal(exc)
            continue
        lines += [json.dumps({**block, "_source": label, "_file": rel_path}, default=str) + "\n" for block in blocks]
    write_text(output, "".join(lines), key)
    count = len(lines)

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
        relocated copies left in the archive for the operator.

    **It never closes a sealed file.** Each sealed file of the archive is opened in memory first (see
    :mod:`mind_mem.backup_keys`). ``moved_aside`` names the folder that holds the present files when the archive has other
    keys; ``left_in_archive`` names the members that do not open, which are never written.

    Raises:
        GovernanceBypassError: the gate refused; nothing was extracted.
        ArchiveRefused: sealed files would not open after the restore; nothing was written.
    """
    from .apply_engine import _live_config_kept
    from .governance_gate import get_gate

    ws = os.path.abspath(workspace)
    backup_path = os.path.abspath(backup_path)
    restored = 0
    skipped = 0
    blocked = 0
    refused_ledgers = 0
    ledger_archive = 0
    conflicts: list[str] = []

    with open(backup_path, "rb") as fh:
        archive_digest = hashlib.sha256(fh.read()).hexdigest()

    plan = plan_restore(ws, backup_path, force)  # before the first write: each sealed file of the archive opens, or this refuses
    with tarfile.open(backup_path, "r:gz") as prescan:
        reinstated = block_ids_in_archive(prescan, ws)

    # A ``force`` restore overwrites the live corpus with the archive's
    # version, so anything live and absent from the archive dies here. Only
    # with ``force``: without it every conflicting member is skipped, so
    # nothing is withdrawn and claiming otherwise would be a false record.
    withdrawn = sorted(set(_live_block_ids(ws)) - set(reinstated)) if force else []
    block_ids = sorted(set(reinstated) | set(withdrawn))

    record = {
        "archive": os.path.basename(backup_path),
        "archive_sha256": archive_digest,
        "reinstated_block_ids": sorted(reinstated),
        "withdrawn_block_ids": withdrawn,
    }

    with (
        tarfile.open(backup_path, "r:gz") as tar,
        get_gate(ws).admit_batch(
            action=RESTORE_VERB,
            batch_id=f"restore:{os.path.basename(backup_path)}",
            block_ids=block_ids,
            content=json.dumps(record, sort_keys=True, default=str),
            tier=IngestTier.RESTAMP,
            actor="backup_restore",
            target_file=os.path.basename(backup_path),
            metadata={
                "door": "backup_restore.restore_workspace",
                "archive": os.path.basename(backup_path),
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
        members = tar.getmembers()
        plan.put_keys({m.name for m in members if m.isfile() and not plan.skips(m.name)} if force else set())
        for member in members:
            if plan.skips(member.name):
                continue
            # The ledgers ride under a prefix no restore extracts: they are
            # in the archive for the operator, not for this loop.
            if member.name == LEDGER_ARCHIVE_PREFIX or member.name.startswith(LEDGER_ARCHIVE_PREFIX + "/"):
                ledger_archive += 1
                continue
            # A pre-5.0.2 archive names the ledgers under their live path.
            # Writing one back IS the rewind this function exists to stop.
            if is_ledger_target(ws, member.name):
                _log.warning("restore_ledger_refused", member=member.name, reason="a restore may not overwrite a ledger of record")
                refused_ledgers += 1
                continue
            # Security: validate every member before extraction
            if not is_safe_tar_member(member, ws):
                _log.warning("tar_member_blocked", member=member.name, reason="path traversal or unsafe member type")
                metrics.inc("restore_workspace_blocked_members")
                blocked += 1
                continue

            member_path = os.path.join(ws, member.name)
            if os.path.exists(member_path) and not force:
                conflicts.append(member.name)
                skipped += 1
            else:
                # Extract by streaming content to a file we open ourselves,
                # rather than using tar.extract which follows symlinks.
                if member.isfile():
                    dest = os.path.join(ws, member.name)
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    src = tar.extractfile(member)
                    if src is not None:
                        with src, open(dest, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                elif member.isdir():
                    os.makedirs(os.path.join(ws, member.name), exist_ok=True)
                else:
                    # Skip anything else (fifos, etc.)
                    continue
                restored += 1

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

    with cli_door((args := parser.parse_args()).workspace):  # a failed start: ERROR, the cause and the workspace on stderr, exit 1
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
            except ArchiveRefused as exc:
                print(f"Restore refused, nothing was written: {exc}", file=sys.stderr)
                raise SystemExit(1) from exc
            print(f"Restored: {result['restored']} file(s)")
            if result["skipped"]:
                print(f"Skipped: {result['skipped']} (existing files)")
            if result["conflicts"]:
                print("Conflicts (use --force to overwrite):")
                for c in result["conflicts"][:10]:
                    print(f"  {c}")
            if result["moved_aside"]:
                print(f"The archive has other keys: the files that were here are in {result['moved_aside']}")
            if result["left_in_archive"]:
                print(f"WARNING: {len(result['left_in_archive'])} sealed file(s) do not open and stay in the archive:", file=sys.stderr)
                for name in result["left_in_archive"]:
                    print(f"  {name}", file=sys.stderr)

        elif not run_command(args):
            parser.print_help()


if __name__ == "__main__":
    main()
