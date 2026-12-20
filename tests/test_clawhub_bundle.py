"""
ClawHub v2.0.1 Bundle Compliance & Security Audit Tests for gemma4-dev.

Verifies:
  1. SKILL.md YAML frontmatter schema (version: 2.0.1, description <= 160 chars,
     homepage, requires.bins & anyBins, NO license:, NO allowed-tools:, NO envVars:).
  2. Zero os.environ / os.getenv reads across all publishable scripts/.
  3. Zero compile() / eval() / exec() / shell=True occurrences across all publishable scripts/.
  4. SKILL.md uses {baseDir}/scripts/ and {baseDir}/references/ with zero bare relative paths.
  5. references/multimodal.md is excluded from the publishable bundle.
  6. All publishable files use LF-only line endings, POSIX-safe paths, and contain zero .pyc/archive leaks.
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
        elif isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Attribute) and node.value.attr == "environ":
                sl = node.slice
                if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                    reads.add(sl.value)
                else:
                    reads.add("<DYNAMIC_ENV_READ>")
    return reads


def _find_forbidden_calls_in_python(py_file: Path) -> list[str]:
    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=py_file.as_posix())
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"compile", "eval", "exec"}:
                violations.append(f"{py_file.name}:{node.lineno}: forbidden builtin {node.func.id}()")
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    violations.append(f"{py_file.name}:{node.lineno}: forbidden shell=True")

    if "shell=True" in source:
        violations.append(f"{py_file.name}: literal 'shell=True' found in source")
    return violations


class TestClawHubBundleCompliance(unittest.TestCase):
    def test_skill_md_frontmatter_schema(self):
        fm = _extract_frontmatter(REPO_ROOT / "SKILL.md")

        self.assertRegex(fm, r"(?m)^name:\s*gemma4-dev\s*$")
        self.assertRegex(fm, r"(?m)^version:\s*2\.0\.1\s*$")
        desc_match = re.search(r'(?m)^description:\s*"(.+)"\s*$', fm)
        self.assertIsNotNone(desc_match, "SKILL.md missing single-line quoted description")
        self.assertLessEqual(len(desc_match.group(1)), 160, "description must be <= 160 chars")
        self.assertIn("<thought>", desc_match.group(1))

        # Forbidden frontmatter keys
        self.assertNotRegex(fm, r"(?m)^license:")
        self.assertNotRegex(fm, r"(?m)^allowed-tools:")
        self.assertNotIn("envVars:", fm)

        # Homepage & binary gating under metadata.openclaw
        self.assertRegex(fm, r"(?m)^\s+homepage:\s*https://github\.com/johngreenfield/gemma4-dev\s*$")
        self.assertIn("requires:", fm)
        self.assertRegex(fm, r"(?m)^\s+bins:\s*\n\s+-\s+git\s*$")
        self.assertIn("anyBins:", fm)
        self.assertRegex(fm, r"(?m)^\s+-\s+python3\s*$")
        self.assertRegex(fm, r"(?m)^\s+-\s+python\s*$")
        self.assertNotRegex(fm, r"(?m)^\s+-\s+rg\s*$")

    def test_skill_md_uses_basedir_and_scope_section(self):
        text = (REPO_ROOT / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("## Scope & Boundaries", text)
        self.assertNotIn("--ignore-missing-wheels", text)
        self.assertNotIn("multimodal.md", text)

        for script_name in [
            "ast_navigator.py",
            "state_anchor.py",
            "safe_patcher.py",
            "test_verifier.py",
            "stream_parser.py",
        ]:
            self.assertIn(f"{{baseDir}}/scripts/{script_name}", text)

        bare_scripts = re.findall(r"(?<!\{baseDir\}/)\bscripts/[a-zA-Z0-9_]+\.py", text)
        self.assertEqual(bare_scripts, [], f"Found bare relative script paths in SKILL.md: {bare_scripts}")

        bare_refs = re.findall(r"(?<!\{baseDir\}/)\breferences/[a-zA-Z0-9_-]+\.md", text)
        self.assertEqual(bare_refs, [], f"Found bare relative reference paths in SKILL.md: {bare_refs}")

    def test_zero_env_vars_and_zero_forbidden_calls_in_publishable_scripts(self):
        publishable = _collect_publishable_files(REPO_ROOT)
        py_files = [p for p in publishable if p.suffix == ".py"]
        self.assertEqual(len(py_files), 5)

        actual_reads: set[str] = set()
        forbidden_violations: list[str] = []
        for py_file in py_files:
            actual_reads.update(_find_env_var_reads_in_python(py_file))
            forbidden_violations.extend(_find_forbidden_calls_in_python(py_file))

        self.assertEqual(actual_reads, set(), f"Found env var reads in publishable scripts: {actual_reads}")
        self.assertEqual(forbidden_violations, [], f"Found forbidden calls: {forbidden_violations}")

    def test_publishable_bundle_lf_only_and_clean(self):
        publishable = _collect_publishable_files(REPO_ROOT)
        rel_paths = [p.relative_to(REPO_ROOT).as_posix() for p in publishable]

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
        ]:
            self.assertIn(required, rel_paths)

        # references/multimodal.md must be excluded from publishable bundle
        self.assertNotIn("references/multimodal.md", rel_paths)
        # ...but still present in the GitHub repo
        self.assertTrue((REPO_ROOT / "references" / "multimodal.md").exists())

        for rel in rel_paths:
            self.assertFalse(rel.startswith("archive/"), f"Archive leaked: {rel}")
            self.assertFalse(rel.startswith("tests/"), f"Tests leaked: {rel}")
            self.assertFalse(rel.startswith("examples/"), f"Examples leaked: {rel}")
            self.assertFalse(rel.endswith((".pyc", ".pyo", ".pyd")), f"Bytecode leaked: {rel}")
            self.assertNotIn("__pycache__", rel)
            self.assertNotIn("\\", rel)

        for path in publishable:
            raw = path.read_bytes()
            self.assertNotIn(
                b"\r\n",
                raw,
                f"CRLF detected in publishable file: {path.relative_to(REPO_ROOT).as_posix()}",
            )


if __name__ == "__main__":
    unittest.main()
