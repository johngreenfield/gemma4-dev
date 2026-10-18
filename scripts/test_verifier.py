"""
Phase 3 Test Verifier & Diff Guardrail Module for SWE-Gemma 4.

Provides fast, token-efficient compression of pytest failure output and
guardrail validation for unified git diffs to prevent modifications to
protected test/configuration files.
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Pattern, Set

PROTECTED_PATTERNS: List[Pattern] = [
    re.compile(r"^tests(?:/|$)", re.IGNORECASE),
    re.compile(r"/tests(?:/|$)", re.IGNORECASE),
    re.compile(r"(?:^|/)test_[^/]+\.py$", re.IGNORECASE),
    re.compile(r"(?:^|/)[^/]+_test\.py$", re.IGNORECASE),
    re.compile(r"(?:^|/)conftest\.py$", re.IGNORECASE),
    re.compile(r"(?:^|/)pytest\.ini$", re.IGNORECASE),
    re.compile(r"(?:^|/)pyproject\.toml$", re.IGNORECASE),
]


def is_protected_file(path_str: str) -> bool:
    """Checks whether a given file path belongs to a protected test or config file."""
    norm_path = path_str.replace("\\", "/").strip().lstrip("/")
    return any(pattern.search(norm_path) for pattern in PROTECTED_PATTERNS)


def validate_clean_diff(diff_text: str) -> Dict[str, Any]:
    """
    Inspects a unified git diff string and detects if any modified file touches protected paths:
    test_*.py, *_test.py, tests/, conftest.py, pytest.ini, pyproject.toml.

    Returns:
      {
        "is_clean": bool,
        "modified_files": list[str],
        "protected_violations": list[str],
        "patch_size": int
      }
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
                if b_path.startswith("b/"):
                    b_path = b_path[2:]
                elif b_path.startswith("a/"):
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
    is_clean = len(protected_violations) == 0

    return {
        "is_clean": is_clean,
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

    # Find the final summary line
    summary_line = ""
    for line in reversed(lines):
        line_s = line.strip()
        if re.search(r"={2,}\s+.*(?:passed|failed|error|skipped|xfailed).*\s+={2,}", line_s, re.IGNORECASE):
            summary_line = line_s
            break
        elif line_s.startswith("=") and line_s.endswith("="):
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
        result = extracted[:half] + [truncated_marker] + extracted[-(max_lines - half - 1):]
    else:
        result = extracted

    return "\n".join(result).strip()


def main():
    parser = argparse.ArgumentParser(description="Test Verifier & Diff Guardrail for SWE-Gemma 4.")
    parser.add_argument("--diff", type=str, help="Path to unified diff file or diff text")
    parser.add_argument("--pytest-log", type=str, help="Path to raw pytest log file to compress")
    parser.add_argument("--max-lines", type=int, default=40, help="Max lines for compressed pytest output")

    args = parser.parse_args()

    if args.diff:
        diff_path = Path(args.diff)
        diff_text = diff_path.read_text(encoding="utf-8") if diff_path.exists() else args.diff
        result = validate_clean_diff(diff_text)
        print(json.dumps(result, indent=2))

    elif args.pytest_log:
        log_path = Path(args.pytest_log)
        if not log_path.exists():
            print(f"Error: Log file not found: {log_path}", file=sys.stderr)
            sys.exit(1)
        raw_output = log_path.read_text(encoding="utf-8")
        compressed = compress_pytest_output(raw_output, max_lines=args.max_lines)
        print(compressed)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
