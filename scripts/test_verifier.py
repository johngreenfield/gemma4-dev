"""
Dual-Stage Test Verifier & Diff Guardrail Module for Gemma 4 Developer Skill (gemma4-dev).

Capabilities:
  1. Dual-Stage Test Execution (strictly shell=False with runner allowlist):
     - Stage 1: Targeted failure reproduction / focused test run first.
     - Stage 2: Broader regression suite second (only if Stage 1 passes).
     - Auto-detects pytest, unittest, phpunit / composer test, npm test, cargo test,
       and go test, with allowlisted --cmd / --stage1-cmd / --stage2-cmd overrides.
  2. Compact Traceback Compression:
     - Compresses verbose pytest/test logs into <40-line surgical failure digests.
  3. Clean Diff Guardrail:
     - Validates unified git diffs against protected test/config paths.

Uses strictly the Python standard library and reads zero environment variables.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Pattern, Set, Union

PROTECTED_PATTERNS: List[Pattern[str]] = [
    re.compile(r"^tests(?:/|$)", re.IGNORECASE),
    re.compile(r"/tests(?:/|$)", re.IGNORECASE),
    re.compile(r"(?:^|/)test_[^/]+\.py$", re.IGNORECASE),
    re.compile(r"(?:^|/)[^/]+_test\.py$", re.IGNORECASE),
    re.compile(r"(?:^|/)conftest\.py$", re.IGNORECASE),
    re.compile(r"(?:^|/)pytest\.ini$", re.IGNORECASE),
    re.compile(r"(?:^|/)pyproject\.toml$", re.IGNORECASE),
]

MISSING_WHEEL_RE = re.compile(
    r"(?:ModuleNotFoundError|ImportError): No module named ['\"]([^'\"]+)['\"]"
)

ALLOWED_TEST_RUNNERS: Set[str] = {
    "pytest",
    "python",
    "python3",
    "py",
    "phpunit",
    "composer",
    "npm",
    "npx",
    "pnpm",
    "yarn",
    "vitest",
    "jest",
    "cargo",
    "go",
}

FORBIDDEN_SHELL_TOKENS: tuple[str, ...] = (";", "&&", "||", "|", "`", "$(")


def _normalize_exe_name(executable: str) -> str:
    name = Path(executable).name.lower()
    for ext in (".exe", ".cmd", ".bat", ".ps1"):
        if name.endswith(ext):
            name = name[: -len(ext)]
            break
    if re.fullmatch(r"python3(?:\.\d+)?", name):
        return "python3"
    return name


def parse_and_validate_command(
    cmd: Union[str, List[str]],
    workspace: Path,
) -> List[str]:
    """
    Parses a command into an argv list (without invoking a shell) and enforces:
      - Non-empty argv
      - Zero shell control tokens (;, &&, ||, |, `, $()
      - Executable basename in ALLOWED_TEST_RUNNERS (and if a path is given,
        either sys.executable or a path contained inside workspace)
    """
    if isinstance(cmd, str):
        for bad in FORBIDDEN_SHELL_TOKENS:
            if bad in cmd:
                raise ValueError(f"Rejected forbidden shell control token '{bad}' in command.")
        argv = shlex.split(cmd, posix=(os.name != "nt"))
        # Strip surrounding quotes left by non-POSIX Windows shlex splitting
        if os.name == "nt":
            cleaned: List[str] = []
            for tok in argv:
                if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
                    cleaned.append(tok[1:-1])
                else:
                    cleaned.append(tok)
            argv = cleaned
    else:
        argv = list(cmd)

    if not argv or not argv[0].strip():
        raise ValueError("Empty test command is not allowed.")

    for tok in argv:
        for bad in FORBIDDEN_SHELL_TOKENS:
            if bad in tok:
                raise ValueError(f"Rejected forbidden shell control token '{bad}' in argument.")

    exe = argv[0]
    base_name = _normalize_exe_name(exe)
    if base_name not in ALLOWED_TEST_RUNNERS:
        raise ValueError(
            f"Executable '{exe}' (normalized: '{base_name}') is not in the allowed test runner list."
        )

    has_path_sep = ("/" in exe) or ("\\" in exe)
    if has_path_sep:
        exe_path = Path(exe)
        ws_root = workspace.resolve()
        resolved_exe = (ws_root / exe_path).resolve() if not exe_path.is_absolute() else exe_path.resolve()
        sys_exe = Path(sys.executable).resolve() if sys.executable else None
        is_sys_python = sys_exe is not None and resolved_exe == sys_exe
        if not is_sys_python and not resolved_exe.is_relative_to(ws_root):
            raise ValueError(
                f"Executable path '{exe}' must be a bare allowlisted runner or contained within workspace."
            )

    return argv


def is_protected_file(path_str: str) -> bool:
    """Checks whether a given file path belongs to a protected test or config file."""
    norm_path = path_str.replace("\\", "/").strip().lstrip("/")
    return any(pattern.search(norm_path) for pattern in PROTECTED_PATTERNS)


def validate_clean_diff(diff_text: str) -> Dict[str, Any]:
    """
    Inspects a unified git diff string and detects if any modified file touches protected paths:
    test_*.py, *_test.py, tests/, conftest.py, pytest.ini, pyproject.toml.
    """
    if not diff_text:
        return {
            "is_clean": True,
            "modified_files": [],
            "protected_violations": [],
            "patch_size": 0,
        }

    patch_size = len(diff_text.encode("utf-8"))
    modified_files: List[str] = []
    seen: Set[str] = set()

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                b_path = parts[3]
                if b_path.startswith("b/") or b_path.startswith("a/"):
                    b_path = b_path[2:]
                if b_path and b_path != "/dev/null" and b_path not in seen:
                    seen.add(b_path)
                    modified_files.append(b_path)
        elif line.startswith("+++ "):
            parts = line.split()
            if len(parts) >= 2:
                b_path = parts[1]
                if b_path.startswith("b/"):
                    b_path = b_path[2:]
                if b_path and b_path != "/dev/null" and b_path not in seen:
                    seen.add(b_path)
                    modified_files.append(b_path)
        elif line.startswith("--- "):
            parts = line.split()
            if len(parts) >= 2:
                a_path = parts[1]
                if a_path.startswith("a/"):
                    a_path = a_path[2:]
                if a_path and a_path != "/dev/null" and a_path not in seen:
                    seen.add(a_path)
                    modified_files.append(a_path)

    protected_violations = [f for f in modified_files if is_protected_file(f)]
    return {
        "is_clean": len(protected_violations) == 0,
        "modified_files": modified_files,
        "protected_violations": protected_violations,
        "patch_size": patch_size,
    }


def compress_pytest_output(raw_output: str, max_lines: int = 40) -> str:
    """
    Extracts the FAILURES / ERRORS section, failing 'E   ...' assertion lines,
    file:line references, and the final summary line from verbose pytest output.
    Strips internal framework stack frames and caps output to max_lines.
    """
    if not raw_output or not raw_output.strip():
        return ""

    lines = raw_output.splitlines()

    summary_line = ""
    for line in reversed(lines):
        line_s = line.strip()
        if re.search(r"={2,}\s+.*(?:passed|failed|error|skipped|xfailed).*\s+={2,}", line_s, re.IGNORECASE):
            summary_line = line_s
            break
        if line_s.startswith("=") and line_s.endswith("="):
            summary_line = line_s
            break

    failing_lines = [l for l in lines if l.startswith("FAILED ") or l.startswith("ERROR ")]

    extracted: List[str] = []
    in_failure_section = False
    in_summary_info = False

    failure_header_re = re.compile(r"^={2,}\s+(?:FAILURES|ERRORS)\s+={2,}")
    section_break_re = re.compile(r"^={2,}\s+.*\s+={2,}")
    test_header_re = re.compile(r"^_{2,}\s+.*\s+_{2,}")
    location_re = re.compile(r"^(?:[\w.-]+/)*[\w.-]+\.py:\d+:")
    framework_frame_re = re.compile(r"(?:/site-packages/|/_pytest/|/pluggy/|/dist-packages/|/lib/python\d)")

    for line in lines:
        line_str = line.rstrip()

        if failure_header_re.search(line_str):
            in_failure_section = True
            extracted.append(line_str)
            continue

        if "short test summary info" in line_str.lower():
            in_summary_info = True
            in_failure_section = False
            extracted.append(line_str)
            continue

        if in_summary_info:
            if line_str.startswith("FAILED ") or line_str.startswith("ERROR "):
                extracted.append(line_str)
            elif section_break_re.search(line_str):
                in_summary_info = False
            continue

        if in_failure_section:
            if line_str.startswith("---") and "Captured" in line_str:
                continue

            if section_break_re.search(line_str) and not failure_header_re.search(line_str):
                in_failure_section = False
                continue

            if framework_frame_re.search(line_str):
                continue

            if (
                test_header_re.search(line_str)
                or line_str.startswith("E   ")
                or line_str.startswith("E  ")
                or line_str == "E"
                or line_str.startswith(">   ")
                or line_str.startswith("> ")
                or location_re.search(line_str.strip())
                or "AssertionError" in line_str
                or "Error:" in line_str
                or "Exception:" in line_str
            ):
                extracted.append(line_str)

    if not extracted:
        if failing_lines:
            extracted.extend(failing_lines)
        else:
            extracted = [l for l in lines if not framework_frame_re.search(l)][:max_lines]

    if summary_line and (not extracted or extracted[-1] != summary_line):
        extracted.append(summary_line)

    if len(extracted) > max_lines:
        half = (max_lines - 2) // 2
        omitted_count = len(extracted) - max_lines + 1
        truncated_marker = f"... [{omitted_count} lines omitted] ..."
        result = extracted[:half] + [truncated_marker] + extracted[-(max_lines - half - 1) :]
    else:
        result = extracted

    return "\n".join(result).strip()


def detect_test_runner(workspace: Union[str, Path]) -> Dict[str, Any]:
    """
    Auto-detects the project test runner in workspace:
      - pytest (pyproject.toml / pytest.ini / conftest.py / tests/)
      - phpunit / composer test (phpunit.xml / phpunit.xml.dist / composer.json)
      - npm test (package.json with scripts.test)
      - cargo test (Cargo.toml)
      - go test (go.mod)
      - unittest (Python project fallback)
    """
    ws = Path(workspace).resolve()
    py_exe = sys.executable or "python3"

    pyproject = ws / "pyproject.toml"
    has_pytest_marker = (
        (ws / "pytest.ini").exists()
        or (ws / "conftest.py").exists()
        or (ws / "tests" / "conftest.py").exists()
    )
    if not has_pytest_marker and pyproject.exists():
        try:
            content = pyproject.read_text(encoding="utf-8", errors="ignore")
            if "pytest" in content:
                has_pytest_marker = True
        except OSError:
            pass
    if not has_pytest_marker and (ws / "tests").is_dir():
        if any((ws / "tests").glob("test_*.py")) or any((ws / "tests").glob("*_test.py")):
            has_pytest_marker = True

    if has_pytest_marker:
        return {
            "runner": "pytest",
            "stage1_base": [py_exe, "-m", "pytest", "--tb=short", "-q", "--no-header"],
            "stage2_cmd": [py_exe, "-m", "pytest", "--tb=short", "-q", "--no-header"],
        }

    phpunit_xml = (ws / "phpunit.xml").exists() or (ws / "phpunit.xml.dist").exists()
    vendor_phpunit = ws / "vendor" / "bin" / "phpunit"
    composer_json = ws / "composer.json"
    composer_has_test = False
    if composer_json.exists():
        try:
            comp_data = json.loads(composer_json.read_text(encoding="utf-8"))
            scripts = comp_data.get("scripts", {})
            if isinstance(scripts, dict) and "test" in scripts:
                composer_has_test = True
            req_dev = comp_data.get("require-dev", {})
            if isinstance(req_dev, dict) and any("phpunit" in k for k in req_dev):
                phpunit_xml = True
        except (OSError, json.JSONDecodeError):
            pass

    if phpunit_xml:
        phpunit_cmd = [str(vendor_phpunit)] if vendor_phpunit.exists() else ["phpunit"]
        return {
            "runner": "phpunit",
            "stage1_base": phpunit_cmd,
            "stage2_cmd": phpunit_cmd,
        }
    if composer_has_test:
        return {
            "runner": "composer",
            "stage1_base": ["composer", "test", "--"],
            "stage2_cmd": ["composer", "test"],
        }

    package_json = ws / "package.json"
    if package_json.exists():
        try:
            pkg = json.loads(package_json.read_text(encoding="utf-8"))
            if isinstance(pkg.get("scripts"), dict) and "test" in pkg["scripts"]:
                return {
                    "runner": "npm",
                    "stage1_base": ["npm", "test", "--"],
                    "stage2_cmd": ["npm", "test"],
                }
        except (OSError, json.JSONDecodeError):
            pass

    if (ws / "Cargo.toml").exists():
        return {
            "runner": "cargo",
            "stage1_base": ["cargo", "test"],
            "stage2_cmd": ["cargo", "test"],
        }

    if (ws / "go.mod").exists():
        return {
            "runner": "go",
            "stage1_base": ["go", "test"],
            "stage2_cmd": ["go", "test", "./..."],
        }

    if any(ws.glob("*.py")) or (ws / "tests").is_dir():
        return {
            "runner": "unittest",
            "stage1_base": [py_exe, "-m", "unittest"],
            "stage2_cmd": [py_exe, "-m", "unittest", "discover"],
        }

    return {
        "runner": "unknown",
        "stage1_base": [],
        "stage2_cmd": [],
    }


def _build_stage1_cmd(
    detected: Dict[str, Any],
    target: Optional[str] = None,
    filter_expr: Optional[str] = None,
) -> List[str]:
    runner = detected["runner"]
    base = list(detected["stage1_base"])
    if not base:
        return []

    if runner == "pytest":
        if target:
            base.append(target)
        if filter_expr:
            base.extend(["-k", filter_expr])
    elif runner in ("phpunit", "composer"):
        if filter_expr:
            base.extend(["--filter", filter_expr])
        if target:
            base.append(target)
    elif runner == "npm":
        if target:
            base.append(target)
        if filter_expr:
            base.append(filter_expr)
    elif runner == "cargo":
        if filter_expr:
            base.append(filter_expr)
        elif target:
            base.append(target)
    elif runner == "go":
        if filter_expr:
            base.extend(["-run", filter_expr])
        base.append(target or "./...")
    elif runner == "unittest":
        if target:
            base.append(target)
        else:
            base.append("discover")
    return base


def _execute_stage(
    cmd: Union[List[str], str],
    workspace: Path,
    timeout: int,
    max_lines: int,
) -> Dict[str, Any]:
    try:
        argv = parse_and_validate_command(cmd, workspace)
    except ValueError as exc:
        return {
            "command": cmd if isinstance(cmd, str) else " ".join(cmd),
            "returncode": 2,
            "passed": False,
            "dependency_error": False,
            "missing_modules": [],
            "output": f"Command rejected: {exc}",
        }

    cmd_display = " ".join(shlex.quote(c) for c in argv)

    if not Path(argv[0]).exists() and shutil.which(argv[0]) is None:
        return {
            "command": cmd_display,
            "returncode": 127,
            "passed": False,
            "dependency_error": False,
            "missing_modules": [],
            "output": f"Command not found: {argv[0]}",
        }

    try:
        proc = subprocess.run(
            argv,
            cwd=str(workspace),
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        missing_modules = sorted(set(MISSING_WHEEL_RE.findall(combined)))
        passed = proc.returncode == 0
        return {
            "command": cmd_display,
            "returncode": proc.returncode,
            "passed": passed,
            "dependency_error": (not passed) and bool(missing_modules),
            "missing_modules": missing_modules,
            "output": compress_pytest_output(combined, max_lines=max_lines),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "command": cmd_display,
            "returncode": 124,
            "passed": False,
            "dependency_error": False,
            "missing_modules": [],
            "output": f"Timed out after {timeout}s: {exc}",
        }


def run_dual_stage_verification(
    workspace: Union[str, Path],
    *,
    target: Optional[str] = None,
    filter_expr: Optional[str] = None,
    stage1_cmd: Optional[str] = None,
    stage2_cmd: Optional[str] = None,
    cmd_override: Optional[str] = None,
    run_stage2: bool = True,
    timeout: int = 120,
    max_lines: int = 40,
) -> Dict[str, Any]:
    """
    Runs Dual-Stage Verification (strictly shell=False):
      - Stage 1: Targeted reproduction / focused test.
      - Stage 2: Broader regression suite (runs only if Stage 1 passes and run_stage2=True).
    """
    ws = Path(workspace).resolve()
    detected = detect_test_runner(ws)

    s1_exec: Union[List[str], str]
    if cmd_override:
        s1_exec = cmd_override
    elif stage1_cmd:
        s1_exec = stage1_cmd
    else:
        s1_exec = _build_stage1_cmd(detected, target=target, filter_expr=filter_expr)

    if not s1_exec:
        return {
            "runner": detected["runner"],
            "stage1": {
                "command": "",
                "returncode": 2,
                "passed": False,
                "dependency_error": False,
                "missing_modules": [],
                "output": "No test runner detected; pass --cmd to override.",
            },
            "stage2": None,
            "overall_passed": False,
        }

    stage1_result = _execute_stage(
        s1_exec,
        ws,
        timeout=timeout,
        max_lines=max_lines,
    )

    stage2_result: Optional[Dict[str, Any]] = None
    if stage1_result["passed"] and run_stage2 and not cmd_override:
        s2_exec: Union[List[str], str] = stage2_cmd if stage2_cmd else detected["stage2_cmd"]
        if s2_exec:
            stage2_result = _execute_stage(
                s2_exec,
                ws,
                timeout=timeout,
                max_lines=max_lines,
            )

    overall_passed = stage1_result["passed"] and (stage2_result is None or stage2_result["passed"])
    return {
        "runner": detected["runner"],
        "stage1": stage1_result,
        "stage2": stage2_result,
        "overall_passed": overall_passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dual-Stage Test Verifier & Diff Guardrail for gemma4-dev."
    )
    parser.add_argument("--workspace", type=str, default=None, help="Workspace directory (default: cwd).")
    parser.add_argument("--target", type=str, default=None, help="Targeted test file/module for Stage 1.")
    parser.add_argument("-k", "--filter", dest="filter_expr", type=str, default=None, help="Test filter expression for Stage 1.")
    parser.add_argument("--cmd", type=str, default=None, help="Override verification command (allowlisted runner, shell=False).")
    parser.add_argument("--stage1-cmd", type=str, default=None, help="Explicit Stage 1 test command (allowlisted runner, shell=False).")
    parser.add_argument("--stage2-cmd", type=str, default=None, help="Explicit Stage 2 test command (allowlisted runner, shell=False).")
    parser.add_argument("--stage1-only", action="store_true", help="Run only Stage 1 targeted verification.")
    parser.add_argument("--timeout", type=int, default=120, help="Per-stage timeout in seconds.")
    parser.add_argument("--max-lines", type=int, default=40, help="Max lines for compressed failure output.")
    parser.add_argument("--detect", action="store_true", help="Print auto-detected test runner and exit.")
    parser.add_argument("--diff", type=str, help="Path to unified diff file, '-' for stdin, or diff text.")
    parser.add_argument("--pytest-log", type=str, help="Path to raw pytest log file to compress.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")

    args = parser.parse_args()

    if args.diff:
        if args.diff == "-":
            diff_text = sys.stdin.read()
        else:
            diff_path = Path(args.diff)
            diff_text = diff_path.read_text(encoding="utf-8") if diff_path.exists() else args.diff
        result = validate_clean_diff(diff_text)
        print(json.dumps(result, indent=2))
        if not result["is_clean"]:
            sys.exit(1)
        return

    if args.pytest_log:
        log_path = Path(args.pytest_log)
        if not log_path.exists():
            print(f"Error: Log file not found: {log_path}", file=sys.stderr)
            sys.exit(1)
        raw_output = log_path.read_text(encoding="utf-8")
        print(compress_pytest_output(raw_output, max_lines=args.max_lines))
        return

    ws = Path(args.workspace) if args.workspace else Path.cwd()
    if args.detect:
        print(json.dumps(detect_test_runner(ws), indent=2))
        return

    report = run_dual_stage_verification(
        ws,
        target=args.target,
        filter_expr=args.filter_expr,
        stage1_cmd=args.stage1_cmd,
        stage2_cmd=args.stage2_cmd,
        cmd_override=args.cmd,
        run_stage2=not args.stage1_only,
        timeout=args.timeout,
        max_lines=args.max_lines,
    )

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"[runner={report['runner']}] overall_passed={report['overall_passed']}")
        print(f"--- Stage 1 ({'PASS' if report['stage1']['passed'] else 'FAIL'}): {report['stage1']['command']} ---")
        if report["stage1"]["output"]:
            print(report["stage1"]["output"])
        if report["stage2"] is not None:
            print(f"--- Stage 2 ({'PASS' if report['stage2']['passed'] else 'FAIL'}): {report['stage2']['command']} ---")
            if report["stage2"]["output"]:
                print(report["stage2"]["output"])

    if not report["overall_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
