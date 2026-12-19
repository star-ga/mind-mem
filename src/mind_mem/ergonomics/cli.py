# Copyright 2026 STARGA, Inc.
"""``mm tui``, ``mm sync``, ``mm inline`` and ``mm export --markdown``: each refuses while ``v4.agent_ergonomics`` is off."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable

from .flag import DISABLED, enabled

EXIT_DISABLED = 2
EXIT_REFUSED = 3
#: The layer tag on the parsers and options this module adds.
LAYER = "agent_ergonomics"


def _workspace() -> str:
    return os.path.realpath(os.environ.get("MIND_MEM_WORKSPACE", "").strip() or os.getcwd())


def _gated(run: Callable[[argparse.Namespace, str], int]) -> Callable[[argparse.Namespace], int]:
    def _cmd(args: argparse.Namespace) -> int:
        workspace = _workspace()
        if not enabled(workspace):
            print(f"error: {DISABLED}", file=sys.stderr)
            return EXIT_DISABLED
        return run(args, workspace)

    return _cmd


def _tui(args: argparse.Namespace, workspace: str) -> int:
    from . import tui

    if args.once:
        print(tui.render_text(tui.snapshot(workspace)), end="")
        return 0
    return tui.run(workspace)  # pragma: no cover - needs a terminal


def _sync(args: argparse.Namespace, workspace: str) -> int:
    from . import team_sync

    sync_dir = args.dir or os.path.join(workspace, team_sync.DEFAULT_DIR)
    try:
        if args.sync_cmd == "export":
            result: dict[str, Any] = team_sync.export(workspace, sync_dir)
        else:
            result = team_sync.import_chunks(workspace, sync_dir)
    except team_sync.SyncError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _inline(args: argparse.Namespace, workspace: str) -> int:
    from .inline_syntax import stage_relations

    if args.vault and not os.path.isdir(args.vault):
        print(f"error: not a folder: {args.vault}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(stage_relations(workspace, vault=args.vault), indent=2, sort_keys=True))
    return 0


def _markdown(args: argparse.Namespace, workspace: str) -> int:
    from .markdown_export import MarkdownExportError, export

    try:
        result = export(workspace, args.markdown)
    except MarkdownExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def add_parsers(sub: Any) -> None:
    """Register ``tui``, ``sync`` and ``inline``, and add ``--markdown DIR`` to the existing ``export``."""
    p_tui = sub.add_parser("tui", help="Read-only terminal browser: blocks, proposals, contradictions, evidence chain.")
    p_tui.add_argument("--once", action="store_true", help="Print the four panels as text and exit.")
    p_tui.set_defaults(func=_gated(_tui))

    p_sync = sub.add_parser("sync", help="Git-portable team sync through append-only content-addressed chunk files.")
    ssub = p_sync.add_subparsers(dest="sync_cmd", required=True)
    for name, text in (("export", "Write new chunks for the admitted corpus."), ("import", "Stage chunks this workspace lacks.")):
        p = ssub.add_parser(name, help=text)
        p.add_argument("--dir", default="", help="Chunk folder (default: <workspace>/.mind-mem/sync).")
        p.set_defaults(func=_gated(_sync))

    p_inline = sub.add_parser("inline", help="Stage edge proposals for '- relation [[Target]]' lines in block bodies or vault notes.")
    p_inline.add_argument("--vault", default="", metavar="DIR", help="Read the Markdown notes under DIR instead of the block bodies.")
    p_inline.set_defaults(func=_gated(_inline))
    for parser in (p_tui, p_sync, p_inline):
        parser.mind_mem_layer = LAYER  # type: ignore[attr-defined]  # the generated reference files them apart

    p_export = sub.choices.get("export")
    if p_export is None:
        return
    p_export.add_argument(
        "--markdown", default="", metavar="DIR", action=_MarkdownView, help="Write a read-only Markdown view of the admitted corpus."
    ).mind_mem_layer = LAYER  # type: ignore[attr-defined]


class _MarkdownView(argparse.Action):
    """``--markdown DIR`` routes ``mm export`` to the view; without it ``export`` keeps its own handler."""

    def __call__(self, parser: Any, namespace: argparse.Namespace, values: Any, option_string: str | None = None) -> None:
        setattr(namespace, self.dest, values)
        namespace.func = _gated(_markdown)
