"""
Cross-OS Kaggle ADK Submission Packager for SWE-Gemma 4.

Validates the agent configuration, normalizes line endings (CRLF -> LF),
ensures POSIX paths within the zip archive, and packages submission.zip
for the Gemma 4 Developer Agent competition.
"""

import json
import os
from pathlib import Path
import re
import sys
import zipfile

try:
    import yaml
except ImportError:
    yaml = None

REQUIRED_MODEL = "gemma-4-31b-it-qat-w4a16-ct"


def validate_yaml_model(yaml_path: Path) -> str:
    """
    Validates that a YAML configuration declares the required Gemma 4 model.
    Raises ValueError if the model is missing or differs from REQUIRED_MODEL.
    """
    if not yaml_path.exists():
        raise ValueError(f"YAML file not found: {yaml_path}")

    content = yaml_path.read_text(encoding="utf-8")
    model_name = None

    if yaml is not None:
        try:
            data = yaml.safe_load(content)
            if isinstance(data, dict):
                model_name = data.get("model")
        except Exception as e:
            raise ValueError(f"Failed to parse YAML file {yaml_path}: {e}") from e
    else:
        # Fallback regex extraction if PyYAML is not available
        match = re.search(r"^\s*model:\s*['\"]?([^'\"\s\r\n]+)['\"]?", content, re.MULTILINE)
        if match:
            model_name = match.group(1).strip()

    if model_name != REQUIRED_MODEL:
        raise ValueError(
            f"Invalid model '{model_name}' in {yaml_path}. "
            f"Expected strictly '{REQUIRED_MODEL}'."
        )

    return model_name


def validate_model_declarations(submission_dir: Path) -> None:
    """
    Validates agent.yaml and any sub_agents/*.yaml in the submission source directory.
    """
    agent_yaml = submission_dir / "agent.yaml"
    if not agent_yaml.exists():
        raise ValueError(f"Missing required agent.yaml at {agent_yaml}")

    validate_yaml_model(agent_yaml)

    sub_agents_dir = submission_dir / "sub_agents"
    if sub_agents_dir.exists() and sub_agents_dir.is_dir():
        for sub_agent_file in sorted(sub_agents_dir.glob("*.y*ml")):
            validate_yaml_model(sub_agent_file)


def normalize_line_endings(data: bytes) -> bytes:
    """
    Converts Windows CRLF (\\r\\n) line endings to Unix LF (\\n).
    """
    return data.replace(b"\r\n", b"\n")


def build_submission(
    repo_root: Path = None,
    submission_dir: Path = None,
    output_zip: Path = None,
) -> Path:
    """
    Packages the Kaggle ADK submission bundle into a zip file with:
    1. Model declaration validation against REQUIRED_MODEL.
    2. Helper scripts injected into skills/ast_surgeon/scripts/.
    3. Normalization of all line endings to LF (zero \\r\\n bytes).
    4. POSIX normalized forward-slash archive paths.
    """
    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent

    if submission_dir is None:
        submission_dir = repo_root / "kaggle_submission"

    if output_zip is None:
        output_zip = repo_root / "submission.zip"

    if not submission_dir.exists():
        raise ValueError(f"Submission directory does not exist: {submission_dir}")

    # Step 1: Validate model declarations
    validate_model_declarations(submission_dir)

    # Step 2: Build zip archive
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    archived_files = set()

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Package everything under submission_dir
        for file_path in sorted(submission_dir.rglob("*")):
            if file_path.is_file():
                rel_posix = file_path.relative_to(submission_dir).as_posix().replace("\\", "/")
                raw_bytes = file_path.read_bytes()
                clean_bytes = normalize_line_endings(raw_bytes)
                zf.writestr(rel_posix, clean_bytes)
                archived_files.add(rel_posix)

        # Inoculate helper scripts from repo scripts/ into skills/ast_surgeon/scripts/
        scripts_dir = repo_root / "scripts"
        stream_parser_src = scripts_dir / "stream_parser.py"
        if stream_parser_src.exists():
            target_arcname = "skills/ast_surgeon/scripts/stream_parser.py"
            raw_bytes = stream_parser_src.read_bytes()
            clean_bytes = normalize_line_endings(raw_bytes)
            zf.writestr(target_arcname, clean_bytes)
            archived_files.add(target_arcname)

    return output_zip


def main():
    repo_root = Path(__file__).resolve().parent.parent
    output_zip = repo_root / "submission.zip"
    print(f"Building Kaggle ADK submission package at {output_zip}...")
    try:
        built_zip = build_submission(repo_root=repo_root, output_zip=output_zip)
        print(f"Successfully packaged {built_zip.name} ({built_zip.stat().st_size} bytes)")
        with zipfile.ZipFile(built_zip, "r") as zf:
            print("Archive contents:")
            for info in zf.infolist():
                print(f"  - {info.filename} ({info.file_size} bytes)")
    except Exception as e:
        print(f"Error during submission build: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
