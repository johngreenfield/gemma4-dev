"""
ClawHub v2.0.2 Bundle Compliance & Security Hardening Tests for gemma4-dev.

Verifies via AST scan across ALL publishable scripts/:
  1. Zero subprocess imports or calls.
  2. Zero tempfile imports.
  3. Zero os.environ, os.getenv, os.system, os.popen, compile, eval, exec.
  4. SKILL.md YAML frontmatter schema (version: 2.0.2, description <= 160 chars,
     homepage, requires.bins & anyBins, NO license:, NO allowed-tools:, NO envVars:).
  5. Version 2.0.2 synced across SKILL.md, _meta.json, and skill-card.md.
  6. SKILL.md uses {baseDir}/scripts/ and {baseDir}/references/ with zero bare relative paths.
  7. references/multimodal.md is excluded; 10-file publishable bundle uses LF-only and POSIX paths.
"""

import ast
import fnmatch
import json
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


def _audit_python_ast(py_file: Path) -> list[str]:
    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=py_file.as_posix())
    violations: list[str] = []

    forbidden_modules = {"subprocess", "tempfile"}
    forbidden_builtins = {"compile", "eval", "exec"}
    forbidden_os_attrs = {"environ", "getenv", "system", "popen"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in forbidden_modules:
                    violations.append(f"{py_file.name}:{node.lineno}: forbidden import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top in forbidden_modules:
                violations.append(f"{py_file.name}:{node.lineno}: forbidden from-import '{node.module}'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in forbidden_builtins:
                violations.append(f"{py_file.name}:{node.lineno}: forbidden builtin '{node.func.id}()'")
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"getenv", "system", "popen"}:
                violations.append(f"{py_file.name}:{node.lineno}: forbidden call '.{node.func.attr}()'")
        elif isinstance(node, ast.Attribute):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "os"
                and node.attr in forbidden_os_attrs
            ):
                violations.append(f"{py_file.name}:{node.lineno}: forbidden 'os.{node.attr}'")

    return violations


class TestClawHubBundleCompliance(unittest.TestCase):
    def test_skill_md_frontmatter_and_version_parity(self):
        fm = _extract_frontmatter(REPO_ROOT / "SKILL.md")

        self.assertRegex(fm, r"(?m)^name:\s*gemma4-dev\s*$")
        self.assertRegex(fm, r"(?m)^version:\s*2\.0\.2\s*$")
        desc_match = re.search(r'(?m)^description:\s*"(.+)"\s*$', fm)
        self.assertIsNotNone(desc_match, "SKILL.md missing single-line quoted description")
        self.assertLessEqual(len(desc_match.group(1)), 160, "description must be <= 160 chars")
        self.assertIn("<thought>", desc_match.group(1))

        self.assertNotRegex(fm, r"(?m)^license:")
        self.assertNotRegex(fm, r"(?m)^allowed-tools:")
        self.assertNotIn("envVars:", fm)

        self.assertRegex(fm, r"(?m)^\s+homepage:\s*https://github\.com/johngreenfield/gemma4-dev\s*$")
        self.assertIn("requires:", fm)
        self.assertRegex(fm, r"(?m)^\s+bins:\s*\n\s+-\s+git\s*$")
        self.assertIn("anyBins:", fm)
        self.assertRegex(fm, r"(?m)^\s+-\s+python3\s*$")
        self.assertRegex(fm, r"(?m)^\s+-\s+python\s*$")
        self.assertNotRegex(fm, r"(?m)^\s+-\s+rg\s*$")

        meta = json.loads((REPO_ROOT / "_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["version"], "2.0.2")

        skill_card = (REPO_ROOT / "skill-card.md").read_text(encoding="utf-8")
        self.assertIn("2.0.2", skill_card)

    def test_skill_md_uses_basedir_and_scope_section(self):
        text = (REPO_ROOT / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("## Scope & Boundaries", text)
        self.assertIn(".gemma4-anchors", text)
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

    def test_publishable_scripts_zero_subprocess_zero_tempfile_zero_forbidden(self):
        publishable = _collect_publishable_files(REPO_ROOT)
        py_files = [p for p in publishable if p.suffix == ".py"]
        self.assertEqual(len(py_files), 5)

        all_violations: list[str] = []
        for py_file in py_files:
            all_violations.extend(_audit_python_ast(py_file))

        self.assertEqual(
            all_violations,
            [],
            f"Security AST audit violations in publishable scripts: {all_violations}",
        )

    def test_publishable_bundle_10_files_lf_only_and_clean(self):
        publishable = _collect_publishable_files(REPO_ROOT)
        rel_paths = [p.relative_to(REPO_ROOT).as_posix() for p in publishable]

        expected = sorted(
            [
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
            ]
        )
        self.assertEqual(sorted(rel_paths), expected)
        self.assertTrue((REPO_ROOT / "references" / "multimodal.md").exists())

        for path in publishable:
            rel = path.relative_to(REPO_ROOT).as_posix()
            self.assertNotIn("\\", rel)
            self.assertNotIn(
                b"\r\n",
                path.read_bytes(),
                f"CRLF detected in publishable file: {rel}",
            )


if __name__ == "__main__":
    unittest.main()
