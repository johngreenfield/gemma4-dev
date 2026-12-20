"""
Unit tests for scripts/test_verifier.py (Dual-Stage Test Verifier & Diff Guardrail).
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

from scripts.test_verifier import (
    compress_pytest_output,
    detect_test_runner,
    is_protected_file,
    run_dual_stage_verification,
    validate_clean_diff,
)


class TestTestVerifier(unittest.TestCase):
    def test_is_protected_file(self):
        self.assertTrue(is_protected_file("tests/test_routing.py"))
        self.assertTrue(is_protected_file("tests/sub/test_deep.py"))
        self.assertTrue(is_protected_file("conftest.py"))
        self.assertTrue(is_protected_file("app/conftest.py"))
        self.assertTrue(is_protected_file("pytest.ini"))
        self.assertTrue(is_protected_file("pyproject.toml"))
        self.assertTrue(is_protected_file("fastapi/tests/test_api.py"))
        self.assertTrue(is_protected_file("pkg/test_foo.py"))
        self.assertTrue(is_protected_file("pkg/foo_test.py"))

        self.assertFalse(is_protected_file("fastapi/routing.py"))
        self.assertFalse(is_protected_file("scripts/stream_parser.py"))

    def test_validate_clean_diff_clean_and_violations(self):
        clean_diff = (
            "diff --git a/pkg/routing.py b/pkg/routing.py\n"
            "--- a/pkg/routing.py\n"
            "+++ b/pkg/routing.py\n"
            "@@ -1,1 +1,1 @@\n-old\n+new\n"
        )
        res = validate_clean_diff(clean_diff)
        self.assertTrue(res["is_clean"])
        self.assertEqual(res["modified_files"], ["pkg/routing.py"])
        self.assertEqual(res["protected_violations"], [])

        dirty_diff = clean_diff + (
            "diff --git a/tests/test_routing.py b/tests/test_routing.py\n"
            "--- a/tests/test_routing.py\n"
            "+++ b/tests/test_routing.py\n"
            "@@ -1,1 +1,1 @@\n-a\n+b\n"
        )
        res_dirty = validate_clean_diff(dirty_diff)
        self.assertFalse(res_dirty["is_clean"])
        self.assertIn("tests/test_routing.py", res_dirty["protected_violations"])

    def test_compress_pytest_output_strips_framework_and_caps(self):
        raw_output = (
            "=================================== FAILURES ===================================\n"
            "__________________________________ test_error __________________________________\n"
            "/usr/local/lib/python3.10/site-packages/starlette/testclient.py:456: in get\n"
            ">       assert response.status_code == 200\n"
            "E       AssertionError: assert 404 == 200\n"
            "tests/test_main.py:42: AssertionError\n"
            "=========================== short test summary info ============================\n"
            "FAILED tests/test_main.py::test_error - AssertionError: assert 404 == 200\n"
            "========================= 1 failed, 1 passed in 0.35s ==========================\n"
        )
        compressed = compress_pytest_output(raw_output, max_lines=40)
        self.assertIn("AssertionError: assert 404 == 200", compressed)
        self.assertIn("FAILED tests/test_main.py::test_error", compressed)
        self.assertNotIn("starlette/testclient.py", compressed)
        self.assertLessEqual(len(compressed.splitlines()), 40)

    def test_detect_test_runner_all_ecosystems(self):
        cases = [
            ("pytest", {"pytest.ini": "[pytest]\n"}),
            ("phpunit", {"phpunit.xml": "<phpunit/>"}),
            ("composer", {"composer.json": json.dumps({"scripts": {"test": "phpunit"}})}),
            ("npm", {"package.json": json.dumps({"scripts": {"test": "vitest"}})}),
            ("cargo", {"Cargo.toml": "[package]\nname = 'demo'\n"}),
            ("go", {"go.mod": "module example.com/demo\n"}),
            ("unittest", {"app.py": "x = 1\n"}),
        ]
        for expected_runner, files in cases:
            with tempfile.TemporaryDirectory() as tmpdir:
                ws = Path(tmpdir)
                for rel, content in files.items():
                    (ws / rel).write_text(content, encoding="utf-8")
                detected = detect_test_runner(ws)
                self.assertEqual(detected["runner"], expected_runner)

    def test_dual_stage_verification_stage1_then_stage2_and_override(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            (ws / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
            (ws / "tests").mkdir()
            (ws / "tests" / "test_math.py").write_text(
                "def test_add():\n    assert 1 + 1 == 2\n\n"
                "def test_sub():\n    assert 3 - 1 == 2\n",
                encoding="utf-8",
            )

            # Both Stage 1 and Stage 2 pass
            report = run_dual_stage_verification(ws, target="tests/test_math.py", filter_expr="test_add")
            self.assertEqual(report["runner"], "pytest")
            self.assertTrue(report["stage1"]["passed"])
            self.assertIsNotNone(report["stage2"])
            self.assertTrue(report["stage2"]["passed"])
            self.assertTrue(report["overall_passed"])

            # Stage 1 failure skips Stage 2
            report_fail = run_dual_stage_verification(
                ws,
                stage1_cmd=f'"{sys.executable}" -c "import sys; print(\'boom\'); sys.exit(1)"',
                stage2_cmd=f'"{sys.executable}" -c "print(\'should_not_run\')"',
            )
            self.assertFalse(report_fail["stage1"]["passed"])
            self.assertIsNone(report_fail["stage2"])
            self.assertFalse(report_fail["overall_passed"])

            # --cmd override runs single stage
            report_override = run_dual_stage_verification(
                ws,
                cmd_override=f'"{sys.executable}" -c "print(\'custom_ok\')"',
            )
            self.assertTrue(report_override["overall_passed"])
            self.assertIsNone(report_override["stage2"])
            self.assertIn("custom_ok", report_override["stage1"]["output"])

    def test_cli_diff_stdin(self):
        diff = "diff --git a/src/app.py b/src/app.py\n--- a/src/app.py\n+++ b/src/app.py\n@@ -1 +1 @@\n-a\n+b\n"
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "test_verifier.py"), "--diff", "-"],
            input=diff,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["is_clean"])


if __name__ == "__main__":
    unittest.main()
