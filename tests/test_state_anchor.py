"""
Unit tests for scripts/state_anchor.py (Session-Scoped Compaction State Anchor).
"""

import os
from pathlib import Path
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
    read_anchor,
    write_anchor,
)


class TestStateAnchor(unittest.TestCase):
    def test_concurrent_sessions_and_workspaces_are_isolated(self):
        with tempfile.TemporaryDirectory() as ws1, tempfile.TemporaryDirectory() as ws2:
            p_ws1_s1 = get_anchor_path(workspace=ws1, session_id="session-alpha")
            p_ws1_s2 = get_anchor_path(workspace=ws1, session_id="session-beta")
            p_ws2_s1 = get_anchor_path(workspace=ws2, session_id="session-alpha")

            self.assertNotEqual(p_ws1_s1, p_ws1_s2)
            self.assertNotEqual(p_ws1_s1, p_ws2_s1)
            self.assertNotEqual(p_ws1_s2, p_ws2_s1)

            # Must live inside OS temp directory, never hardcoded /tmp/anchor.txt or inside workspace
            tmp_root = Path(tempfile.gettempdir()).resolve()
            self.assertTrue(p_ws1_s1.resolve().is_relative_to(tmp_root / ANCHOR_DIR_NAME))
            self.assertNotEqual(p_ws1_s1.as_posix(), "/tmp/anchor.txt")
            self.assertFalse(p_ws1_s1.resolve().is_relative_to(Path(ws1).resolve()))

    def test_env_var_session_id_scoping_and_lifecycle(self):
        with tempfile.TemporaryDirectory() as ws:
            with mock.patch.dict(os.environ, {"GEMMA4_DEV_SESSION_ID": "openclaw-run-42"}):
                path = write_anchor("TARGET: app/main.py:10", workspace=ws)
                try:
                    self.assertTrue(path.exists())
                    self.assertEqual(read_anchor(workspace=ws), "TARGET: app/main.py:10\n")

                    append_anchor("PATCHED: app/main.py", workspace=ws)
                    self.assertEqual(
                        read_anchor(workspace=ws),
                        "TARGET: app/main.py:10\nPATCHED: app/main.py\n",
                    )

                    # A different session sees empty state
                    self.assertEqual(read_anchor(workspace=ws, session_id="other"), "")

                    # Workspace itself remains untouched
                    self.assertEqual(list(Path(ws).iterdir()), [])
                finally:
                    self.assertTrue(clear_anchor(workspace=ws))
                    self.assertEqual(read_anchor(workspace=ws), "")
                    self.assertFalse(clear_anchor(workspace=ws))

    def test_cli_write_read_clear(self):
        with tempfile.TemporaryDirectory() as ws:
            script = str(REPO_ROOT / "scripts" / "state_anchor.py")
            base = [sys.executable, script, "--workspace", ws, "--session", "cli-test"]

            w = subprocess.run(base + ["write", "STEP1: located"], capture_output=True, text=True, check=True)
            self.assertTrue(Path(w.stdout.strip()).exists())

            r = subprocess.run(base + ["read"], capture_output=True, text=True, check=True)
            self.assertEqual(r.stdout, "STEP1: located\n")

            c = subprocess.run(base + ["clear"], capture_output=True, text=True, check=True)
            self.assertIn("CLEARED", c.stdout)


if __name__ == "__main__":
    unittest.main()
