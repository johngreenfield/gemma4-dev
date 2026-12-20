"""
Unit tests for scripts/state_anchor.py (Workspace-Scoped Compaction State Anchor).
"""

from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.state_anchor import (
    ANCHOR_DIR_NAME,
    append_anchor,
    clear_anchor,
    get_anchor_path,
    init_session_id,
    read_anchor,
    validate_session_id,
    write_anchor,
)


class TestStateAnchor(unittest.TestCase):
    def test_init_session_id_is_random_and_valid(self):
        s1 = init_session_id()
        s2 = init_session_id()
        self.assertNotEqual(s1, s2)
        self.assertRegex(s1, r"^[0-9a-f]{16}$")
        self.assertEqual(validate_session_id(s1), s1)

    def test_missing_or_invalid_session_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as ws:
            for bad in [None, "", "../escape", "bad space", "a" * 65, "semi;colon"]:
                with self.assertRaises(ValueError):
                    get_anchor_path(workspace=ws, session_id=bad)

            script = str(REPO_ROOT / "scripts" / "state_anchor.py")
            for subcmd in [["path"], ["read"], ["write", "hello"], ["clear"]]:
                proc = subprocess.run(
                    [sys.executable, script, "--workspace", ws] + subcmd,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("--session", proc.stderr)

    def test_workspace_scoped_isolation_and_no_tmp_paths(self):
        with tempfile.TemporaryDirectory() as ws1, tempfile.TemporaryDirectory() as ws2:
            p_ws1_s1 = get_anchor_path(workspace=ws1, session_id="session-alpha")
            p_ws1_s2 = get_anchor_path(workspace=ws1, session_id="session-beta")
            p_ws2_s1 = get_anchor_path(workspace=ws2, session_id="session-alpha")

            self.assertNotEqual(p_ws1_s1, p_ws1_s2)
            self.assertNotEqual(p_ws1_s1, p_ws2_s1)

            self.assertEqual(p_ws1_s1, Path(ws1).resolve() / ANCHOR_DIR_NAME / "session-alpha.anchor.txt")
            self.assertTrue(p_ws1_s1.resolve().is_relative_to(Path(ws1).resolve()))

    def test_symlink_rejection_for_anchor_dir_and_file(self):
        with tempfile.TemporaryDirectory() as ws:
            orig_is_symlink = Path.is_symlink

            def fake_dir_symlink(self_path: Path) -> bool:
                if self_path.name == ANCHOR_DIR_NAME:
                    return True
                return orig_is_symlink(self_path)

            with mock.patch.object(Path, "is_symlink", fake_dir_symlink):
                with self.assertRaises(ValueError):
                    write_anchor("data", workspace=ws, session_id="sess1")

            def fake_file_symlink(self_path: Path) -> bool:
                if self_path.name.endswith(".anchor.txt"):
                    return True
                return orig_is_symlink(self_path)

            with mock.patch.object(Path, "is_symlink", fake_file_symlink):
                with self.assertRaises(ValueError):
                    write_anchor("data", workspace=ws, session_id="sess1")

    def test_lifecycle_cross_session_isolation_and_dir_cleanup(self):
        with tempfile.TemporaryDirectory() as ws:
            ws_path = Path(ws).resolve()
            anchor_dir = ws_path / ANCHOR_DIR_NAME
            sid_a = init_session_id()
            sid_b = init_session_id()

            path_a = write_anchor("TARGET: app/main.py:10", workspace=ws, session_id=sid_a)
            self.assertTrue(path_a.exists())
            self.assertTrue(anchor_dir.exists())
            self.assertEqual(read_anchor(workspace=ws, session_id=sid_a), "TARGET: app/main.py:10\n")

            append_anchor("PATCHED: app/main.py", workspace=ws, session_id=sid_a)
            self.assertEqual(
                read_anchor(workspace=ws, session_id=sid_a),
                "TARGET: app/main.py:10\nPATCHED: app/main.py\n",
            )

            # Second session sees empty state, and writing keeps dir alive after clearing sid_a
            self.assertEqual(read_anchor(workspace=ws, session_id=sid_b), "")
            write_anchor("OTHER SESSION", workspace=ws, session_id=sid_b)

            self.assertTrue(clear_anchor(workspace=ws, session_id=sid_a))
            self.assertEqual(read_anchor(workspace=ws, session_id=sid_a), "")
            self.assertTrue(anchor_dir.exists())

            # Clearing the last anchor removes .gemma4-anchors/ cleanly
            self.assertTrue(clear_anchor(workspace=ws, session_id=sid_b))
            self.assertFalse(anchor_dir.exists())
            self.assertFalse(clear_anchor(workspace=ws, session_id=sid_b))

    def test_cli_init_write_read_clear(self):
        with tempfile.TemporaryDirectory() as ws:
            script = str(REPO_ROOT / "scripts" / "state_anchor.py")
            init_proc = subprocess.run(
                [sys.executable, script, "init"],
                capture_output=True,
                text=True,
                check=True,
            )
            sid = init_proc.stdout.strip()
            self.assertTrue(re.fullmatch(r"[0-9a-f]{16}", sid))

            base = [sys.executable, script, "--workspace", ws, "--session", sid]
            w = subprocess.run(base + ["write", "STEP1: located"], capture_output=True, text=True, check=True)
            self.assertTrue(Path(w.stdout.strip()).exists())

            r = subprocess.run(base + ["read"], capture_output=True, text=True, check=True)
            self.assertEqual(r.stdout, "STEP1: located\n")

            c = subprocess.run(base + ["clear"], capture_output=True, text=True, check=True)
            self.assertIn("CLEARED", c.stdout)
            self.assertFalse((Path(ws) / ANCHOR_DIR_NAME).exists())


if __name__ == "__main__":
    unittest.main()
