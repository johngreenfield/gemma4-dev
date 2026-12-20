"""
Session-Scoped State Anchor Helper for Gemma 4 Developer Skill (gemma4-dev).

Replaces hardcoded /tmp/anchor.txt with a workspace- and session-scoped temp
file inside tempfile.gettempdir(), preventing collisions across concurrent
OpenClaw sessions while keeping the target repository working tree clean.

Declared optional environment variable:
  - GEMMA4_DEV_SESSION_ID (required: false)
"""

import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from typing import Optional, Union


ANCHOR_DIR_NAME = "gemma4-dev-anchors"


def _resolve_workspace(workspace: Optional[Union[str, Path]] = None) -> Path:
    base = Path(workspace) if workspace is not None else Path.cwd()
    return base.resolve()


def _resolve_session_id(session_id: Optional[str] = None) -> str:
    if session_id is not None:
        return session_id
    return os.environ.get("GEMMA4_DEV_SESSION_ID", "")


def get_anchor_path(
    workspace: Optional[Union[str, Path]] = None,
    session_id: Optional[str] = None,
) -> Path:
    """
    Returns a deterministic, collision-resistant anchor file path inside
    tempfile.gettempdir()/gemma4-dev-anchors/, hashed by canonical workspace
    path and optional session identifier.
    """
    ws = _resolve_workspace(workspace)
    sid = _resolve_session_id(session_id)
    key = f"{ws.as_posix()}\0{sid}".encode("utf-8")
    digest = hashlib.sha256(key).hexdigest()[:16]
    anchor_dir = Path(tempfile.gettempdir()) / ANCHOR_DIR_NAME
    return anchor_dir / f"{digest}.anchor.txt"


def write_anchor(
    content: str,
    workspace: Optional[Union[str, Path]] = None,
    session_id: Optional[str] = None,
) -> Path:
    """Overwrites the session-scoped anchor file with LF-normalized content."""
    anchor_path = get_anchor_path(workspace=workspace, session_id=session_id)
    anchor_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = content.replace("\r\n", "\n")
    if normalized and not normalized.endswith("\n"):
        normalized += "\n"
    with anchor_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(normalized)
    return anchor_path


def append_anchor(
    content: str,
    workspace: Optional[Union[str, Path]] = None,
    session_id: Optional[str] = None,
) -> Path:
    """Appends a breadcrumb line to the session-scoped anchor file."""
    anchor_path = get_anchor_path(workspace=workspace, session_id=session_id)
    anchor_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = content.replace("\r\n", "\n")
    if normalized and not normalized.endswith("\n"):
        normalized += "\n"
    with anchor_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(normalized)
    return anchor_path


def read_anchor(
    workspace: Optional[Union[str, Path]] = None,
    session_id: Optional[str] = None,
) -> str:
    """Reads the session-scoped anchor file, returning empty string if absent."""
    anchor_path = get_anchor_path(workspace=workspace, session_id=session_id)
    if not anchor_path.exists():
        return ""
    return anchor_path.read_text(encoding="utf-8")


def clear_anchor(
    workspace: Optional[Union[str, Path]] = None,
    session_id: Optional[str] = None,
) -> bool:
    """Removes the session-scoped anchor file if it exists."""
    anchor_path = get_anchor_path(workspace=workspace, session_id=session_id)
    if anchor_path.exists():
        anchor_path.unlink()
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Session-scoped compaction state anchor for gemma4-dev."
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default=None,
        help="Workspace root directory (defaults to current working directory).",
    )
    parser.add_argument(
        "--session",
        type=str,
        default=None,
        help="Session identifier (defaults to GEMMA4_DEV_SESSION_ID if set).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("path", help="Print the resolved anchor file path.")
    subparsers.add_parser("read", help="Print the current anchor contents.")
    subparsers.add_parser("clear", help="Delete the anchor file for this session.")

    write_p = subparsers.add_parser("write", help="Overwrite the anchor contents.")
    write_p.add_argument("text", nargs="?", default=None, help="Anchor text (or read from stdin).")

    append_p = subparsers.add_parser("append", help="Append a line to the anchor.")
    append_p.add_argument("text", nargs="?", default=None, help="Anchor text (or read from stdin).")

    args = parser.parse_args()

    if args.command == "path":
        print(get_anchor_path(workspace=args.workspace, session_id=args.session).as_posix())
    elif args.command == "read":
        text = read_anchor(workspace=args.workspace, session_id=args.session)
        if text:
            sys.stdout.write(text)
    elif args.command == "clear":
        removed = clear_anchor(workspace=args.workspace, session_id=args.session)
        print("CLEARED" if removed else "NOT_FOUND")
    elif args.command == "write":
        payload = args.text if args.text is not None else sys.stdin.read()
        path = write_anchor(payload, workspace=args.workspace, session_id=args.session)
        print(path.as_posix())
    elif args.command == "append":
        payload = args.text if args.text is not None else sys.stdin.read()
        path = append_anchor(payload, workspace=args.workspace, session_id=args.session)
        print(path.as_posix())


if __name__ == "__main__":
    main()
