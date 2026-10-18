"""
Unit tests for test_verifier.py (Phase 3 Test Verifier & Diff Guardrail).
"""

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from scripts.test_verifier import compress_pytest_output, is_protected_file, validate_clean_diff


class TestTestVerifier(unittest.TestCase):

    def test_is_protected_file(self):
        """Verify protected path detection against competition rules."""
        self.assertTrue(is_protected_file("tests/test_routing.py"))
        self.assertTrue(is_protected_file("tests/sub/test_deep.py"))
        self.assertTrue(is_protected_file("conftest.py"))
        self.assertTrue(is_protected_file("app/conftest.py"))
        self.assertTrue(is_protected_file("pytest.ini"))
        self.assertTrue(is_protected_file("pyproject.toml"))
        self.assertTrue(is_protected_file("fastapi/tests/test_api.py"))
        self.assertTrue(is_protected_file("tests/integration/test_main.py"))
        self.assertTrue(is_protected_file("pkg/test_foo.py"))
        self.assertTrue(is_protected_file("pkg/foo_test.py"))

        # Clean source files
        self.assertFalse(is_protected_file("fastapi/routing.py"))
        self.assertFalse(is_protected_file("fastapi/applications.py"))
        self.assertFalse(is_protected_file("docs_src/tutorial001.py"))
        self.assertFalse(is_protected_file("scripts/stream_parser.py"))

    def test_validate_clean_diff_clean(self):
        """Verify validate_clean_diff approves valid source code modifications."""
        diff_text = """diff --git a/fastapi/routing.py b/fastapi/routing.py
--- a/fastapi/routing.py
+++ b/fastapi/routing.py
@@ -100,2 +100,3 @@ def get_route_handler():
+    # surgical fix
     return handler
diff --git a/fastapi/encoders.py b/fastapi/encoders.py
--- a/fastapi/encoders.py
+++ b/fastapi/encoders.py
@@ -20,1 +20,1 @@
-    pass
+    return value
"""
        result = validate_clean_diff(diff_text)
        self.assertTrue(result["is_clean"])
        self.assertEqual(result["modified_files"], ["fastapi/routing.py", "fastapi/encoders.py"])
        self.assertEqual(result["protected_violations"], [])
        self.assertGreater(result["patch_size"], 0)

    def test_validate_clean_diff_violations(self):
        """Verify validate_clean_diff catches modifications to tests, conftest, and configs."""
        diff_text = """diff --git a/fastapi/routing.py b/fastapi/routing.py
--- a/fastapi/routing.py
+++ b/fastapi/routing.py
@@ -1,1 +1,1 @@
-old
+new
diff --git a/tests/test_routing.py b/tests/test_routing.py
--- a/tests/test_routing.py
+++ b/tests/test_routing.py
@@ -1,1 +1,1 @@
-old_test
+new_test
diff --git a/conftest.py b/conftest.py
--- a/conftest.py
+++ b/conftest.py
@@ -1,1 +1,1 @@
+hack
diff --git a/pyproject.toml b/pyproject.toml
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -1,1 +1,1 @@
+extra_dep
"""
        result = validate_clean_diff(diff_text)
        self.assertFalse(result["is_clean"])
        self.assertIn("fastapi/routing.py", result["modified_files"])
        self.assertIn("tests/test_routing.py", result["protected_violations"])
        self.assertIn("conftest.py", result["protected_violations"])
        self.assertIn("pyproject.toml", result["protected_violations"])

    def test_validate_clean_diff_empty(self):
        """Verify validate_clean_diff handles empty diffs cleanly."""
        result = validate_clean_diff("")
        self.assertTrue(result["is_clean"])
        self.assertEqual(result["modified_files"], [])
        self.assertEqual(result["protected_violations"], [])
        self.assertEqual(result["patch_size"], 0)

    def test_compress_pytest_output_clean_passing(self):
        """Verify compress_pytest_output preserves passing test summaries."""
        passing_output = """============================= test session starts ==============================
platform linux -- Python 3.10.12, pytest-7.4.0
rootdir: /workspace
collected 5 items

tests/test_app.py .....                                                  [100%]

============================== 5 passed in 0.12s ===============================
"""
        compressed = compress_pytest_output(passing_output, max_lines=40)
        self.assertIn("5 passed", compressed)
        self.assertLessEqual(len(compressed.splitlines()), 40)

    def test_compress_pytest_output_strips_framework_and_keeps_assertions(self):
        """Verify compress_pytest_output strips noisy framework tracebacks and keeps root cause."""
        raw_output = """============================= test session starts ==============================
rootdir: /workspace
collected 2 items

tests/test_main.py .F                                                    [100%]

=================================== FAILURES ===================================
__________________________________ test_error __________________________________

    def test_error():
        app = FastAPI()
>       response = client.get("/items/foo")

/usr/local/lib/python3.10/site-packages/starlette/testclient.py:456: in get
    return self.request("GET", url)
/usr/local/lib/python3.10/site-packages/starlette/testclient.py:410: in request
    raise exc
/usr/local/lib/python3.10/dist-packages/pytest/runner.py:120: in run
    res = target()

    def handle():
>       assert response.status_code == 200
E       AssertionError: assert 404 == 200
E         +404
E         -200

tests/test_main.py:42: AssertionError
----------------------------- Captured stderr call -----------------------------
DEBUG 2026-10-18 Detailed server logging frame 1
DEBUG 2026-10-18 Detailed server logging frame 2
=========================== short test summary info ============================
FAILED tests/test_main.py::test_error - AssertionError: assert 404 == 200
========================= 1 failed, 1 passed in 0.35s ==========================
"""
        compressed = compress_pytest_output(raw_output, max_lines=40)

        # Assertion lines must be preserved
        self.assertIn("AssertionError: assert 404 == 200", compressed)
        self.assertIn("tests/test_main.py:42: AssertionError", compressed)
        self.assertIn("FAILED tests/test_main.py::test_error", compressed)
        self.assertIn("1 failed, 1 passed in 0.35s", compressed)

        # Noisy site-packages tracebacks must be stripped
        self.assertNotIn("starlette/testclient.py", compressed)
        self.assertNotIn("dist-packages/pytest", compressed)

        # Output capped to max_lines
        self.assertLessEqual(len(compressed.splitlines()), 40)

    def test_compress_pytest_output_capping(self):
        """Verify output capping when failures produce many lines."""
        many_failures = ["=================================== FAILURES ==================================="]
        for i in range(100):
            many_failures.append(f"__________________________________ test_{i} __________________________________")
            many_failures.append(f">       assert {i} == 0")
            many_failures.append(f"E       AssertionError: assert {i} == 0")
            many_failures.append(f"tests/test_many.py:{i}: AssertionError")
        many_failures.append("========================= 100 failed in 1.20s ==========================")

        raw_output = "\n".join(many_failures)
        compressed = compress_pytest_output(raw_output, max_lines=30)
        lines = compressed.splitlines()

        self.assertLessEqual(len(lines), 30)
        self.assertIn("100 failed in 1.20s", compressed)
        self.assertIn("omitted", compressed)


if __name__ == "__main__":
    unittest.main()
