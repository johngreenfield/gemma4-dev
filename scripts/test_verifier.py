"""
Dual-Stage Test Verifier & Diff Guardrail Module for Gemma 4 Developer Skill (gemma4-dev).

Capabilities:
  1. Dual-Stage Test Execution:
     - Stage 1: Targeted failure reproduction / focused test run first.
     - Stage 2: Broader regression suite second (only if Stage 1 passes).
     - Auto-detects pytest, unittest, npm test, phpunit / composer test, cargo test,
       and go test, with full --cmd / --stage1-cmd / --stage2-cmd override flags.
  2. Compact Traceback Compression:
     - Compresses verbose pytest/test logs into <40-line surgical failure digests.
  3. Clean Diff Guardrail:
     - Validates unified git diffs against protected test/config paths.

Uses strictly the Python standard library and reads zero environment variables.
"""

import argparse
import json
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
      - unittest (Python project fallback)
      - phpunit / composer test (phpunit.xml / phpunit.xml.dist / composer.json)
      - npm test (package.json with scripts.test)
      - cargo test (Cargo.toml)
      - go test (go.mod)
    """
    ws = Path(workspace).resolve()
    py_exe = sys.executable or "python3"

    # 1. Python pytest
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

    # 2. PHP (phpunit / composer test)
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

    # 3. Node / npm test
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

    # 4. Rust / cargo test
    if (ws / "Cargo.toml").exists():
        return {
            "runner": "cargo",
            "stage1_base": ["cargo", "test"],
            "stage2_cmd": ["cargo", "test"],
        }

    # 5. Go / go test
    if (ws / "go.mod").exists():
        return {
            "runner": "go",
            "stage1_base": ["go", "test"],
            "stage2_cmd": ["go", "test", "./..."],
        }

    # 6. Python unittest fallback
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
    elif runner == "phpunit":
        if filter_expr:
            base.extend(["--filter", filter_expr])
        if target:
            base.append(target)
    elif runner == "composer":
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
    ignore_missing_wheels: bool = False,
) -> Dict[str, Any]:
    use_shell = isinstance(cmd, str)
    cmd_display = cmd if isinstance(cmd, str) else " ".join(shlex.quote(c) for c in cmd)

    if not use_shell and isinstance(cmd, list) and cmd:
        if not Path(cmd[0]).exists() and shutil.which(cmd[0]) is None:
            return {
                "command": cmd_display,
                "returncode": 127,
                "passed": False,
                "missing_wheels": [],
                "output": f"Command not found: {cmd[0]}",
            }

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(workspace),
            shell=use_shell,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        missing_wheels = sorted(set(MISSING_WHEEL_RE.findall(combined)))
        passed = proc.returncode == 0
        if not passed and ignore_missing_wheels and missing_wheels:
            passed = True
        return {
            "command": cmd_display,
            "returncode": proc.returncode,
            "passed": passed,
            "missing_wheels": missing_wheels,
            "output": compress_pytest_output(combined, max_lines=max_lines),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "command": cmd_display,
            "returncode": 124,
            "passed": False,
            "missing_wheels": [],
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
    ignore_missing_wheels: bool = False,
) -> Dict[str, Any]:
    """
    Runs Dual-Stage Verification:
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
                "missing_wheels": [],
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
        ignore_missing_wheels=ignore_missing_wheels,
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
                ignore_missing_wheels=ignore_missing_wheels,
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
    parser.add_argument("--cmd", type=str, default=None, help="Override verification command (runs single stage).")
    parser.add_argument("--stage1-cmd", type=str, default=None, help="Explicit Stage 1 shell command.")
    parser.add_argument("--stage2-cmd", type=str, default=None, help="Explicit Stage 2 shell command.")
    parser.add_argument("--stage1-only", action="store_true", help="Run only Stage 1 targeted verification.")
    parser.add_argument("--timeout", type=int, default=120, help="Per-stage timeout in seconds.")
    parser.add_argument("--max-lines", type=int, default=40, help="Max lines for compressed failure output.")
    parser.add_argument(
        "--ignore-missing-wheels",
        action="store_true",
        help="Treat missing optional test dependency ModuleNotFoundError as non-fatal.",
    )
    parser.add_argument("--detect", action="store_true", help="Print auto-detected test runner and exit.")
    parser.add_argument("--diff", type=str, help="Path to unified diff file or diff text.")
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
        ignore_missing_wheels=args.ignore_missing_wheels,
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
