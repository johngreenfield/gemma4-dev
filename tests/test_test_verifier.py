"""
Unit tests for scripts/test_verifier.py (Pure-Python Test Detector, Compressor & Diff Guardrail).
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
    build_compression_report,
    compress_pytest_output,
    detect_test_runner,
    is_protected_file,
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
            ("pytest", {"pytest.ini": "[pytest]\n"}, "pytest --tb=short -q --no-header tests/test_a.py -k foo"),
            ("phpunit", {"phpunit.xml": "<phpunit/>"}, "phpunit --filter foo tests/test_a.py"),
            ("composer", {"composer.json": json.dumps({"scripts": {"test": "phpunit"}})}, "composer test -- --filter foo tests/test_a.py"),
            ("npm", {"package.json": json.dumps({"scripts": {"test": "vitest"}})}, "npm test -- tests/test_a.py foo"),
            ("cargo", {"Cargo.toml": "[package]\nname = 'demo'\n"}, "cargo test foo"),
            ("go", {"go.mod": "module example.com/demo\n"}, "go test -run foo tests/test_a.py"),
            ("unittest", {"app.py": "x = 1\n"}, "python3 -m unittest tests/test_a.py"),
        ]
        for expected_runner, files, expected_stage1 in cases:
            with tempfile.TemporaryDirectory() as tmpdir:
                ws = Path(tmpdir)
                for rel, content in files.items():
                    (ws / rel).write_text(content, encoding="utf-8")
                detected = detect_test_runner(ws, target="tests/test_a.py", filter_expr="foo")
                self.assertEqual(detected["runner"], expected_runner)
                self.assertEqual(detected["stage1_cmd"], expected_stage1)
                self.assertIsInstance(detected["stage2_cmd"], str)
                self.assertTrue(len(detected["stage2_cmd"]) > 0)

    def test_build_compression_report_never_masks_nonzero_exit(self):
        dep_log = "E   ModuleNotFoundError: No module named 'dirty_equals'\n"
        rep_fail = build_compression_report(dep_log, exit_code=2)
        self.assertFalse(rep_fail["passed"])
        self.assertEqual(rep_fail["exit_code"], 2)
        self.assertTrue(rep_fail["dependency_error"])
        self.assertEqual(rep_fail["missing_modules"], ["dirty_equals"])

        rep_ok = build_compression_report("5 passed in 0.12s\n", exit_code=0)
        self.assertTrue(rep_ok["passed"])
        self.assertFalse(rep_ok["dependency_error"])

    def test_cli_detect_compress_and_diff(self):
        script = str(REPO_ROOT / "scripts" / "test_verifier.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            (ws / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")

            # 1. --detect
            det = subprocess.run(
                [sys.executable, script, "--detect", "--workspace", str(ws), "--target", "tests/t.py", "-k", "ok"],
                capture_output=True,
                text=True,
                check=True,
            )
            det_json = json.loads(det.stdout)
            self.assertEqual(det_json["runner"], "pytest")
            self.assertIn("tests/t.py", det_json["stage1_cmd"])
            self.assertIn("-k ok", det_json["stage1_cmd"])

            # 2. --compress with non-zero exit code preserves failure and flags dependency_error
            comp_fail = subprocess.run(
                [sys.executable, script, "--compress", "--exit-code", "2", "--json"],
                input="ModuleNotFoundError: No module named 'inline_snapshot'\n",
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp_fail.returncode, 2)
            comp_data = json.loads(comp_fail.stdout)
            self.assertFalse(comp_data["passed"])
            self.assertTrue(comp_data["dependency_error"])

            # 3. --compress from --input file with exit code 0
            log_file = ws / "run.log"
            log_file.write_text("== 3 passed in 0.05s ==\n", encoding="utf-8")
            comp_ok = subprocess.run(
                [sys.executable, script, "--compress", "--exit-code", "0", "--input", str(log_file), "--json"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(json.loads(comp_ok.stdout)["passed"])

            # 4. --diff -
            diff = "diff --git a/src/app.py b/src/app.py\n--- a/src/app.py\n+++ b/src/app.py\n@@ -1 +1 @@\n-a\n+b\n"
            diff_proc = subprocess.run(
                [sys.executable, script, "--diff", "-"],
                input=diff,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(json.loads(diff_proc.stdout)["is_clean"])


if __name__ == "__main__":
    unittest.main()
