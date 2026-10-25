"""
Cross-OS Kaggle ADK Submission Packager for SWE-Gemma 4.

Validates the agent configuration, sampling parameters, evaluation limits,
and sub-agent declarations against the official adk-submission schema.
Normalizes line endings (CRLF -> LF), ensures POSIX paths within the zip archive,
and packages submission.zip for the Gemma 4 Developer Agent competition.

Supports both:
1. Streamlined Single-Agent Mode (no skills or subagents in archive).
2. Multi-Agent / Skill-Augmented Mode (packages declared skills and subagents).
"""

import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Set
import zipfile

try:
    import yaml
except ImportError:
    yaml = None

REQUIRED_MODEL = "gemma-4-31b-it-qat-w4a16-ct"

ALLOWED_SAMPLING_KEYS: Set[str] = {
    "temperature",
    "top_p",
    "top_k",
    "max_output_tokens",
    "thinking_config",
    "stop_sequences",
    "candidate_count",
    "presence_penalty",
    "frequency_penalty",
    "seed",
}

ALLOWED_THINKING_KEYS: Set[str] = {
    "thinking_budget",
    "include_thoughts",
}


def load_yaml_with_includes(yaml_path: Path) -> Any:
    """
    Loads a YAML file and validates all !include directives.
    Raises ValueError if any !include target file does not exist.
    """
    if not yaml_path.exists():
        raise ValueError(f"YAML file not found: {yaml_path}")

    content = yaml_path.read_text(encoding="utf-8")
    base_dir = yaml_path.parent

    # Check for !include directives in text and ensure target files exist
    include_pattern = re.compile(r"!include\s+([^\s\r\n]+)")
    for match in include_pattern.finditer(content):
        inc_rel = match.group(1).strip("'\"")
        inc_target = (base_dir / inc_rel).resolve()
        if not inc_target.exists():
            raise ValueError(
                f"!include file does not exist: '{inc_rel}' "
                f"(referenced in {yaml_path.name}, resolved to {inc_target})"
            )

    if yaml is not None:
        class IncludeLoader(yaml.SafeLoader):
            pass

        def include_constructor(loader: yaml.SafeLoader, node: yaml.Node) -> Any:
            rel_path = loader.construct_scalar(node)
            target = (base_dir / rel_path).resolve()
            if not target.exists():
                raise ValueError(
                    f"!include file does not exist: '{rel_path}' (resolved to {target})"
                )
            if target.suffix.lower() in [".yaml", ".yml"]:
                return load_yaml_with_includes(target)
            return target.read_text(encoding="utf-8")

        IncludeLoader.add_constructor("!include", include_constructor)
        try:
            return yaml.load(content, Loader=IncludeLoader)
        except Exception as e:
            if isinstance(e, ValueError):
                raise
            raise ValueError(f"Failed to parse YAML file {yaml_path}: {e}") from e
    else:
        # Fallback dictionary extraction if pyyaml is unavailable
        data: Dict[str, Any] = {}
        for line in content.splitlines():
            line_strip = line.strip()
            if ":" in line_strip and not line_strip.startswith("#"):
                k, v = line_strip.split(":", 1)
                k = k.strip()
                v = v.strip().strip("'\"")
                if k:
                    data[k] = v
        return data


def validate_yaml_model(yaml_path: Path) -> str:
    """
    Validates that a YAML configuration declares the required Gemma 4 model.
    Raises ValueError if the model is missing or differs from REQUIRED_MODEL.
    """
    if not yaml_path.exists():
        raise ValueError(f"YAML file not found: {yaml_path}")

    data = load_yaml_with_includes(yaml_path)
    model_name = None

    if isinstance(data, dict):
        model_name = data.get("model")
    else:
        content = yaml_path.read_text(encoding="utf-8")
        match = re.search(r"^\s*model:\s*['\"]?([^'\"\s\r\n]+)['\"]?", content, re.MULTILINE)
        if match:
            model_name = match.group(1).strip()

    if model_name != REQUIRED_MODEL:
        raise ValueError(
            f"Invalid model '{model_name}' in {yaml_path}. "
            f"Expected strictly '{REQUIRED_MODEL}'."
        )

    return model_name


def validate_sampling_config(sampling_yaml: Path) -> None:
    """
    Validates that configs/sampling.yaml strictly adheres to GenerationConstraints.
    Rejects max_turns, which must be declared in eval_config.yaml.
    """
    if not sampling_yaml.exists():
        raise ValueError(f"Sampling config not found at {sampling_yaml}")

    data = load_yaml_with_includes(sampling_yaml)
    if not isinstance(data, dict):
        raise ValueError(f"Sampling config at {sampling_yaml} must be a dictionary")

    if "max_turns" in data:
        raise ValueError(
            f"{sampling_yaml.name} contains 'max_turns'. "
            f"'max_turns' belongs in eval_config.yaml, not in sampling.yaml."
        )

    for key, val in data.items():
        if key not in ALLOWED_SAMPLING_KEYS:
            raise ValueError(
                f"Invalid key '{key}' in {sampling_yaml.name}. "
                f"Allowed GenerationConstraints keys: {sorted(ALLOWED_SAMPLING_KEYS)}"
            )
        if key == "thinking_config" and isinstance(val, dict):
            for tkey in val.keys():
                if tkey not in ALLOWED_THINKING_KEYS:
                    raise ValueError(
                        f"Invalid key '{tkey}' in thinking_config. "
                        f"Allowed keys: {sorted(ALLOWED_THINKING_KEYS)}"
                    )


def validate_eval_config(eval_yaml: Path) -> None:
    """
    Validates that eval_config.yaml exists and defines required evaluation limits.
    """
    if not eval_yaml.exists():
        raise ValueError(f"Required eval_config.yaml not found at {eval_yaml}")

    data = load_yaml_with_includes(eval_yaml)
    if not isinstance(data, dict) or "evaluation" not in data:
        raise ValueError(f"eval_config.yaml must declare a top-level 'evaluation' dictionary")

    eval_dict = data["evaluation"]
    if not isinstance(eval_dict, dict):
        raise ValueError(f"'evaluation' in eval_config.yaml must be a dictionary")

    required_keys = {"timeout_seconds", "max_tool_calls", "max_time_minutes", "max_turns"}
    missing = required_keys - set(eval_dict.keys())
    if missing:
        raise ValueError(f"eval_config.yaml missing evaluation keys: {sorted(missing)}")


def validate_prompt_template_safety(prompt_text: str) -> None:
    """
    Validates that a prompt template contains no unintended curly braces.
    Google ADK interpolates {variable} patterns in instruction strings against session.state.
    Only explicit placeholders '{problem_description}' and '{hints}' are permitted.
    Raises ValueError if any other '{' or '}' is present in the prompt.
    """
    allowed_placeholders = ["{problem_description}", "{hints}"]
    sanitized = prompt_text
    for placeholder in allowed_placeholders:
        sanitized = sanitized.replace(placeholder, "")

    if "{" in sanitized or "}" in sanitized:
        matches = re.findall(r"\{[^{}]*\}|\{|\}", sanitized)
        raise ValueError(
            f"Unsafe curly brace(s) detected in prompt template: {matches[:5]}. "
            f"Google ADK attempts to interpolate {{variable}} patterns against session.state, "
            f"causing runtime crashes. Only {allowed_placeholders} are permitted."
        )


def validate_cross_file_consistency(
    agent_cfg: Dict[str, Any],
    eval_cfg: Dict[str, Any],
    prompt_text: str,
) -> None:
    """
    Validates cross-file consistency between agent.yaml, eval_config.yaml, and prompts/system.md.
    - Ensures tool-call budget and time budget in eval_config appear in system.md.
    - Ensures that if get_code_neighbors is not declared in agent.yaml tools,
      it is not referenced in system.md.
    """
    eval_dict = eval_cfg.get("evaluation", {}) if isinstance(eval_cfg, dict) else {}
    max_tool_calls = eval_dict.get("max_tool_calls")
    max_time_minutes = eval_dict.get("max_time_minutes")

    if max_tool_calls is not None:
        pattern_calls = f"{max_tool_calls} tool calls"
        pattern_call_hyphen = f"{max_tool_calls}-tool-call"
        if pattern_calls not in prompt_text and pattern_call_hyphen not in prompt_text:
            raise ValueError(
                f"eval_config.yaml max_tool_calls ({max_tool_calls}) not found in system prompt. "
                f"Expected '{pattern_calls}' or '{pattern_call_hyphen}'."
            )

    if max_time_minutes is not None:
        pattern_minutes = f"{max_time_minutes} minutes"
        pattern_minute_hyphen = f"{max_time_minutes}-minute"
        if pattern_minutes not in prompt_text and pattern_minute_hyphen not in prompt_text:
            raise ValueError(
                f"eval_config.yaml max_time_minutes ({max_time_minutes}) not found in system prompt. "
                f"Expected '{pattern_minutes}' or '{pattern_minute_hyphen}'."
            )

    tools = agent_cfg.get("tools", []) if isinstance(agent_cfg, dict) else []
    has_get_code_neighbors = False
    for t in tools:
        if t == "get_code_neighbors":
            has_get_code_neighbors = True
            break
        elif isinstance(t, dict) and t.get("name") == "get_code_neighbors":
            has_get_code_neighbors = True
            break

    if not has_get_code_neighbors and "get_code_neighbors" in prompt_text:
        raise ValueError(
            "'get_code_neighbors' referenced in system prompt but not declared in agent.yaml tools."
        )


def validate_submission_bundle(submission_dir: Path) -> None:
    """
    Performs full schema and file validation across the entire submission bundle.
    """
    agent_yaml = submission_dir / "agent.yaml"
    if not agent_yaml.exists():
        raise ValueError(f"Missing required agent.yaml at {agent_yaml}")
    validate_yaml_model(agent_yaml)
    agent_data = load_yaml_with_includes(agent_yaml)

    # Validate sampling config
    sampling_yaml = submission_dir / "configs" / "sampling.yaml"
    validate_sampling_config(sampling_yaml)

    # Validate evaluation config
    eval_yaml = submission_dir / "eval_config.yaml"
    validate_eval_config(eval_yaml)
    eval_data = load_yaml_with_includes(eval_yaml)

    # Validate prompt template safety for prompts/*.md
    prompts_dir = submission_dir / "prompts"
    system_prompt_text: Optional[str] = None
    if prompts_dir.exists() and prompts_dir.is_dir():
        for prompt_file in sorted(prompts_dir.glob("*.md")):
            content = prompt_file.read_text(encoding="utf-8")
            try:
                validate_prompt_template_safety(content)
            except ValueError as e:
                raise ValueError(f"Prompt template safety error in {prompt_file.name}: {e}") from e
            if prompt_file.name == "system.md":
                system_prompt_text = content

    # Cross-file consistency validation
    if system_prompt_text is not None and isinstance(agent_data, dict) and isinstance(eval_data, dict):
        validate_cross_file_consistency(agent_data, eval_data, system_prompt_text)

    # Validate sub_agents/*.yaml if directory exists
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
    repo_root: Optional[Path] = None,
    submission_dir: Optional[Path] = None,
    output_zip: Optional[Path] = None,
) -> Path:
    """
    Packages the Kaggle ADK submission bundle into a zip file with:
    1. Comprehensive model, sampling, and eval validation.
    2. Resolution and verification of all !include directives.
    3. Conditional packaging: skills/ and sub_agents/ are only packaged if declared in agent.yaml.
    4. Helper scripts (stream_parser.py, ast_navigator.py) bundled if skills/ast_surgeon is declared.
    5. Normalization of all line endings to LF (zero \\r\\n bytes).
    6. POSIX normalized forward-slash archive paths.
    """
    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent

    if submission_dir is None:
        submission_dir = repo_root / "kaggle_submission"

    if output_zip is None:
        output_zip = repo_root / "submission.zip"

    if not submission_dir.exists():
        raise ValueError(f"Submission directory does not exist: {submission_dir}")

    # Validate entire submission bundle
    validate_submission_bundle(submission_dir)

    agent_data = load_yaml_with_includes(submission_dir / "agent.yaml")
    if not isinstance(agent_data, dict):
        agent_data = {}

    declared_skills = set(agent_data.get("skills") or [])
    tools_list = agent_data.get("tools") or []
    has_sub_agents = any(isinstance(t, dict) and "agent_tool" in t for t in tools_list)

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    archived_files: Set[str] = set()

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Package files under submission_dir
        for file_path in sorted(submission_dir.rglob("*")):
            if file_path.is_file():
                rel_posix = file_path.relative_to(submission_dir).as_posix().replace("\\", "/")

                # If file is under skills/, only package if its skill is declared in agent.yaml
                if rel_posix.startswith("skills/"):
                    if not any(
                        rel_posix.startswith(skill.rstrip("/") + "/") or rel_posix == skill
                        for skill in declared_skills
                    ):
                        continue

                # If file is under sub_agents/, only package if agent_tool is in tools
                if rel_posix.startswith("sub_agents/"):
                    if not has_sub_agents:
                        continue

                # If analyzer prompt, only package if sub_agents are active
                if rel_posix == "prompts/analyzer.md" and not has_sub_agents:
                    continue

                raw_bytes = file_path.read_bytes()
                clean_bytes = normalize_line_endings(raw_bytes)
                zf.writestr(rel_posix, clean_bytes)
                archived_files.add(rel_posix)

        # Helper scripts injection: only if skills/ast_surgeon is declared
        if any("ast_surgeon" in skill for skill in declared_skills):
            scripts_dir = repo_root / "scripts"
            bundled_scripts = ["stream_parser.py", "ast_navigator.py"]
            for script_name in bundled_scripts:
                target_arcname = f"skills/ast_surgeon/scripts/{script_name}"
                if target_arcname not in archived_files:
                    script_src = scripts_dir / script_name
                    if script_src.exists():
                        raw_bytes = script_src.read_bytes()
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
            for info in sorted(zf.infolist(), key=lambda x: x.filename):
                print(f"  - {info.filename} ({info.file_size} bytes)")
    except Exception as e:
        print(f"Error during submission build: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
