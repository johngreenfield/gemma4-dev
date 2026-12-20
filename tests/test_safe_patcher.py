"""
Unit tests for scripts/safe_patcher.py (1-Strike Backtick-Safe Python Fallback Patcher).
"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.safe_patcher import DEFAULT_BACKTICK_TOKEN, apply_patch


class TestSafePatcher(unittest.TestCase):
    def test_exact_single_match_with_backtick_token_and_syntax_check(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "example.py"
            target.write_text(
                'def greet(name: str) -> str:\n    """Return `hello` greeting."""\n    return f"hi {name}"\n',
                encoding="utf-8",
                newline="\n",
            )

            res = apply_patch(
                target,
                old_text='    """Return [[BACKTICK]]hello[[BACKTICK]] greeting."""\n    return f"hi {name}"',
                new_text='    """Return [[BACKTICK]]hello[[BACKTICK]] greeting."""\n    return f"hello {name}"',
                backtick_token=DEFAULT_BACKTICK_TOKEN,
                check_syntax=True,
            )
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["matches"], 1)
            self.assertTrue(res["syntax_checked"])

            raw_bytes = target.read_bytes()
            self.assertNotIn(b"\r\n", raw_bytes)
            self.assertIn('return f"hello {name}"', target.read_text(encoding="utf-8"))
            self.assertIn("`hello`", target.read_text(encoding="utf-8"))

    def test_rejects_zero_and_ambiguous_matches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "dup.py"
            target.write_text("x = 1\nx = 1\n", encoding="utf-8")

            res_amb = apply_patch(target, "x = 1", "x = 2")
            self.assertEqual(res_amb["status"], "error")
            self.assertEqual(res_amb["reason"], "ambiguous_match")
            self.assertEqual(res_amb["matches"], 2)

            res_miss = apply_patch(target, "y = 99", "y = 100")
            self.assertEqual(res_miss["status"], "error")
            self.assertEqual(res_miss["reason"], "not_found")
            self.assertEqual(res_miss["matches"], 0)
            # Original content untouched
            self.assertEqual(target.read_text(encoding="utf-8"), "x = 1\nx = 1\n")

    def test_syntax_check_blocks_broken_python_before_write(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "mod.py"
            original = "def ok():\n    return 1\n"
            target.write_text(original, encoding="utf-8")

            res = apply_patch(
                target,
                "return 1",
                "return (1 +",
                check_syntax=True,
            )
            self.assertEqual(res["status"], "error")
            self.assertEqual(res["reason"], "syntax_error")
            self.assertEqual(target.read_text(encoding="utf-8"), original)

    def test_cli_stdin_heredoc_single_turn_patch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "cli_mod.py"
            target.write_text("VAL = 'old'\n", encoding="utf-8")

            payload = json.dumps(
                {
                    "file": str(target),
                    "old": "VAL = 'old'",
                    "new": "VAL = '[[BACKTICK]]new[[BACKTICK]]'",
                    "backtick_token": "[[BACKTICK]]",
                    "check_syntax": True,
                }
            )
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "safe_patcher.py"), "--stdin"],
                input=payload,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            out = json.loads(proc.stdout)
            self.assertEqual(out["status"], "ok")
            self.assertEqual(target.read_text(encoding="utf-8"), "VAL = '`new`'\n")

    def test_workspace_containment_rejects_outside_paths(self):
        with tempfile.TemporaryDirectory() as ws_dir, tempfile.TemporaryDirectory() as outside_dir:
            outside_file = Path(outside_dir) / "secret.py"
            outside_file.write_text("SECRET = 1\n", encoding="utf-8")

            res = apply_patch(
                outside_file,
                "SECRET = 1",
                "SECRET = 2",
                workspace=ws_dir,
            )
            self.assertEqual(res["status"], "error")
            self.assertEqual(res["reason"], "path_outside_workspace")
            self.assertEqual(outside_file.read_text(encoding="utf-8"), "SECRET = 1\n")

            inside_file = Path(ws_dir) / "ok.py"
            inside_file.write_text("X = 1\n", encoding="utf-8")
            res_ok = apply_patch("ok.py", "X = 1", "X = 2", workspace=ws_dir, check_syntax=True)
            self.assertEqual(res_ok["status"], "ok")
            self.assertEqual(inside_file.read_text(encoding="utf-8"), "X = 2\n")


if __name__ == "__main__":
    unittest.main()
