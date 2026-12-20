"""
Unit tests for scripts/state_anchor.py (Explicit Session-Scoped Compaction State Anchor).
"""

from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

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

    def test_concurrent_sessions_and_workspaces_are_isolated(self):
        with tempfile.TemporaryDirectory() as ws1, tempfile.TemporaryDirectory() as ws2:
            p_ws1_s1 = get_anchor_path(workspace=ws1, session_id="session-alpha")
            p_ws1_s2 = get_anchor_path(workspace=ws1, session_id="session-beta")
            p_ws2_s1 = get_anchor_path(workspace=ws2, session_id="session-alpha")

            self.assertNotEqual(p_ws1_s1, p_ws1_s2)
            self.assertNotEqual(p_ws1_s1, p_ws2_s1)
            self.assertNotEqual(p_ws1_s2, p_ws2_s1)

            tmp_root = Path(tempfile.gettempdir()).resolve()
            self.assertTrue(p_ws1_s1.resolve().is_relative_to(tmp_root / ANCHOR_DIR_NAME))
            self.assertNotEqual(p_ws1_s1.as_posix(), "/tmp/anchor.txt")
            self.assertFalse(p_ws1_s1.resolve().is_relative_to(Path(ws1).resolve()))

    def test_lifecycle_and_cross_session_isolation(self):
        with tempfile.TemporaryDirectory() as ws:
            sid_a = init_session_id()
            sid_b = init_session_id()
            path = write_anchor("TARGET: app/main.py:10", workspace=ws, session_id=sid_a)
            try:
                self.assertTrue(path.exists())
                self.assertEqual(read_anchor(workspace=ws, session_id=sid_a), "TARGET: app/main.py:10\n")

                append_anchor("PATCHED: app/main.py", workspace=ws, session_id=sid_a)
                self.assertEqual(
                    read_anchor(workspace=ws, session_id=sid_a),
                    "TARGET: app/main.py:10\nPATCHED: app/main.py\n",
                )

                self.assertEqual(read_anchor(workspace=ws, session_id=sid_b), "")
                self.assertEqual(list(Path(ws).iterdir()), [])
            finally:
                self.assertTrue(clear_anchor(workspace=ws, session_id=sid_a))
                self.assertEqual(read_anchor(workspace=ws, session_id=sid_a), "")
                self.assertFalse(clear_anchor(workspace=ws, session_id=sid_a))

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


if __name__ == "__main__":
    unittest.main()
