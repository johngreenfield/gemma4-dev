"""
ClawHub v2.0.0 Bundle Compliance Tests for gemma4-dev.

Verifies:
  1. SKILL.md YAML frontmatter structure (top-level name, version, description;
     no conflicting license field; metadata.openclaw.requires.bins & anyBins;
     metadata.openclaw.envVars).
  2. Every os.environ / os.getenv read across all publishable scripts/ is
     explicitly declared in SKILL.md envVars (zero undeclared env var reads).
  3. All publishable files (respecting .clawhubignore) use LF-only line endings,
     POSIX-safe paths, and contain zero .pyc / __pycache__ / archive artifacts.
"""

import ast
import fnmatch
from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_clawhubignore(root: Path) -> list[str]:
    ignore_path = root / ".clawhubignore"
    patterns = []
    for raw in ignore_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            patterns.append(line)
    return patterns


def _is_ignored(rel_posix: str, patterns: list[str]) -> bool:
    parts = rel_posix.split("/")
    for pat in patterns:
        if pat.endswith("/"):
            dir_name = pat.rstrip("/")
            if dir_name in parts[:-1] or rel_posix == dir_name or rel_posix.startswith(pat):
                return True
        else:
            if fnmatch.fnmatch(rel_posix, pat) or any(fnmatch.fnmatch(p, pat) for p in parts):
                return True
    return False


def _collect_publishable_files(root: Path) -> list[Path]:
    patterns = _load_clawhubignore(root)
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if rel == ".clawhubignore":
            continue
        if _is_ignored(rel, patterns):
            continue
        files.append(path)
    return files


def _extract_frontmatter(skill_md: Path) -> str:
    text = skill_md.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    if not match:
        raise AssertionError("SKILL.md missing YAML frontmatter delimited by ---")
    return match.group(1)


def _find_env_var_reads_in_python(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=py_file.as_posix())
    reads: set[str] = set()
    for node in ast.walk(tree):
        # os.getenv("VAR") or os.environ.get("VAR")
        if isinstance(node, ast.Call):
            func = node.func
            is_env_call = False
            if isinstance(func, ast.Attribute) and func.attr == "getenv":
                is_env_call = True
            elif (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and isinstance(func.value, ast.Attribute)
                and func.value.attr == "environ"
            ):
                is_env_call = True
            if is_env_call:
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    reads.add(node.args[0].value)
                else:
                    reads.add("<DYNAMIC_ENV_READ>")
        # os.environ["VAR"]
        elif isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Attribute) and node.value.attr == "environ":
                sl = node.slice
                if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                    reads.add(sl.value)
                else:
                    reads.add("<DYNAMIC_ENV_READ>")
    return reads


class TestClawHubBundleCompliance(unittest.TestCase):
    def test_skill_md_frontmatter_schema(self):
        fm = _extract_frontmatter(REPO_ROOT / "SKILL.md")

        # Top-level fields
        self.assertRegex(fm, r"(?m)^name:\s*gemma4-dev\s*$")
        self.assertRegex(fm, r"(?m)^version:\s*2\.0\.0\s*$")
        desc_match = re.search(r'(?m)^description:\s*"(.+)"\s*$', fm)
        self.assertIsNotNone(desc_match, "SKILL.md missing single-line quoted description")
        self.assertLess(len(desc_match.group(1)), 160, "description must be under 160 chars")

        # Must NOT declare conflicting license field in SKILL.md
        self.assertNotRegex(fm, r"(?m)^license:")

        # Homepage under metadata.openclaw
        self.assertRegex(fm, r"(?m)^\s+homepage:\s*https://github\.com/johngreenfield/gemma4-dev\s*$")

        # Binary gating under metadata.openclaw.requires
        self.assertIn("requires:", fm)
        self.assertRegex(fm, r"(?m)^\s+bins:\s*\n\s+-\s+git\s*$")
        self.assertIn("anyBins:", fm)
        self.assertRegex(fm, r"(?m)^\s+-\s+python3\s*$")
        self.assertRegex(fm, r"(?m)^\s+-\s+python\s*$")
        # Must NOT hard-gate on rg
        self.assertNotRegex(fm, r"(?m)^\s+-\s+rg\s*$")

        # Declared optional env var
        self.assertIn("envVars:", fm)
        self.assertIn("GEMMA4_DEV_SESSION_ID", fm)
        self.assertIn("required: false", fm)

    def test_skill_md_uses_basedir_for_scripts_and_references(self):
        text = (REPO_ROOT / "SKILL.md").read_text(encoding="utf-8")
        # Must invoke all bundled scripts via {baseDir}/scripts/
        for script_name in [
            "ast_navigator.py",
            "state_anchor.py",
            "safe_patcher.py",
            "test_verifier.py",
            "stream_parser.py",
        ]:
            self.assertIn(f"{{baseDir}}/scripts/{script_name}", text)

        # Must NOT contain bare relative scripts/<file>.py or references/<file>.md paths
        bare_scripts = re.findall(r"(?<!\{baseDir\}/)\bscripts/[a-zA-Z0-9_]+\.py", text)
        self.assertEqual(bare_scripts, [], f"Found bare relative script paths in SKILL.md: {bare_scripts}")

        bare_refs = re.findall(r"(?<!\{baseDir\}/)\breferences/[a-zA-Z0-9_-]+\.md", text)
        self.assertEqual(bare_refs, [], f"Found bare relative reference paths in SKILL.md: {bare_refs}")

    def test_zero_undeclared_env_vars_in_publishable_scripts(self):
        fm = _extract_frontmatter(REPO_ROOT / "SKILL.md")
        declared_env_vars = set(re.findall(r"(?m)^\s*-\s*name:\s*([A-Z0-9_]+)\s*$", fm))
        self.assertEqual(declared_env_vars, {"GEMMA4_DEV_SESSION_ID"})

        publishable = _collect_publishable_files(REPO_ROOT)
        py_files = [p for p in publishable if p.suffix == ".py"]
        self.assertGreaterEqual(len(py_files), 5)

        actual_reads: set[str] = set()
        for py_file in py_files:
            actual_reads.update(_find_env_var_reads_in_python(py_file))

        undeclared = actual_reads - declared_env_vars
        self.assertEqual(
            undeclared,
            set(),
            f"Found undeclared env var reads in publishable bundle: {undeclared}",
        )
        self.assertEqual(actual_reads, {"GEMMA4_DEV_SESSION_ID"})

    def test_publishable_bundle_lf_only_and_clean(self):
        publishable = _collect_publishable_files(REPO_ROOT)
        rel_paths = [p.relative_to(REPO_ROOT).as_posix() for p in publishable]

        # Expected core files present
        for required in [
            "SKILL.md",
            "README.md",
            "_meta.json",
            "scripts/ast_navigator.py",
            "scripts/safe_patcher.py",
            "scripts/state_anchor.py",
            "scripts/stream_parser.py",
            "scripts/test_verifier.py",
            "references/competition-tuning.md",
            "references/hardware-sizing.md",
            "references/multimodal.md",
        ]:
            self.assertIn(required, rel_paths)

        # Excluded paths must never appear
        for rel in rel_paths:
            self.assertFalse(rel.startswith("archive/"), f"Archive leaked: {rel}")
            self.assertFalse(rel.startswith("tests/"), f"Tests leaked: {rel}")
            self.assertFalse(rel.startswith("examples/"), f"Examples leaked: {rel}")
            self.assertFalse(rel.endswith((".pyc", ".pyo", ".pyd")), f"Bytecode leaked: {rel}")
            self.assertNotIn("__pycache__", rel)
            self.assertNotIn("\\", rel)

        # Every publishable file must use LF line endings only
        for path in publishable:
            raw = path.read_bytes()
            self.assertNotIn(
                b"\r\n",
                raw,
                f"CRLF detected in publishable file: {path.relative_to(REPO_ROOT).as_posix()}",
            )


if __name__ == "__main__":
    unittest.main()
