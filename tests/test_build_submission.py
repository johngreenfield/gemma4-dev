"""
Unit tests for the Kaggle ADK Submission Packager.
"""

from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from scripts.build_kaggle_submission import (
    REQUIRED_MODEL,
    build_submission,
    load_yaml_with_includes,
    normalize_line_endings,
    validate_cross_file_consistency,
    validate_eval_config,
    validate_prompt_template_safety,
    validate_sampling_config,
    validate_submission_bundle,
    validate_yaml_model,
)


class TestBuildKaggleSubmission(unittest.TestCase):
    def setUp(self):
        self.repo_root = REPO_ROOT
        self.submission_dir = self.repo_root / "kaggle_submission"

    def test_normalize_line_endings(self):
        """Verify Windows CRLF is cleanly converted to Unix LF."""
        crlf_bytes = b"def test():\r\n    return 42\r\n"
        expected = b"def test():\n    return 42\n"
        self.assertEqual(normalize_line_endings(crlf_bytes), expected)
        self.assertEqual(normalize_line_endings(expected), expected)

    def test_build_submission_streamlined_v1_2(self):
        """Verify v1.2 streamlined submission produces ultra-clean single-agent archive."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_zip = Path(temp_dir) / "test_submission.zip"
            built_path = build_submission(
                repo_root=self.repo_root,
                submission_dir=self.submission_dir,
                output_zip=temp_zip,
            )

            self.assertTrue(built_path.exists())
            self.assertTrue(zipfile.is_zipfile(built_path))

            with zipfile.ZipFile(built_path, "r") as zf:
                namelist = zf.namelist()

                # Zero backslashes allowed anywhere in archive member names
                for name in namelist:
                    self.assertNotIn(
                        "\\",
                        name,
                        f"Archive member contains Windows backslash: {name}",
                    )

                # Required core files in v1.2 submission bundle
                expected_members = [
                    "agent.yaml",
                    "eval_config.yaml",
                    "configs/sampling.yaml",
                    "prompts/system.md",
                ]

                for expected in expected_members:
                    self.assertIn(
                        expected,
                        namelist,
                        f"Expected file missing from zip archive: {expected}",
                    )

                # Skills and sub_agents should NOT be packaged in single-agent mode
                for name in namelist:
                    self.assertFalse(
                        name.startswith("skills/"),
                        f"Single-agent archive should not contain skills/: {name}",
                    )
                    self.assertFalse(
                        name.startswith("sub_agents/"),
                        f"Single-agent archive should not contain sub_agents/: {name}",
                    )

                # Zero CRLF line endings allowed in any packaged file
                for name in namelist:
                    file_bytes = zf.read(name)
                    self.assertNotIn(
                        b"\r\n",
                        file_bytes,
                        f"CRLF bytes detected in packaged file: {name}",
                    )

    def test_build_submission_v1_9_configuration(self):
        """Verify v1.9 submission uses 6-tool core, restored temperature (1.0), 45-call/7-min budget, Sliding-Window Journal, Compound Turn-1 search, and Two-Stage Sibling Regression Pytest."""
        agent_data = load_yaml_with_includes(self.submission_dir / "agent.yaml")
        tools = agent_data.get("tools", [])

        # 1. Exact 6 tools (get_code_neighbors removed)
        expected_tools = [
            "run_command",
            "read_file",
            "edit_file",
            "write_file",
            "get_status",
            "submit_patch",
        ]
        self.assertEqual(tools, expected_tools)
        self.assertNotIn("get_code_neighbors", tools)
        self.assertNotIn("search_similar_code", tools)
        self.assertNotIn("get_code_subgraph", tools)

        # 2. Operational budgets updated in eval_config.yaml (45 calls, 7 minutes, 50 turns)
        eval_data = load_yaml_with_includes(self.submission_dir / "eval_config.yaml")
        eval_cfg = eval_data.get("evaluation", {})
        self.assertEqual(eval_cfg.get("timeout_seconds"), 240)
        self.assertEqual(eval_cfg.get("max_tool_calls"), 45)
        self.assertEqual(eval_cfg.get("max_time_minutes"), 7)
        self.assertEqual(eval_cfg.get("max_turns"), 50)

        # 3. Sampling config restored to v1.5 proven temperature 1.0 and thinking_budget 4096
        sampling_data = load_yaml_with_includes(self.submission_dir / "configs" / "sampling.yaml")
        self.assertEqual(sampling_data.get("temperature"), 1.0)
        self.assertEqual(sampling_data.get("top_p"), 0.95)
        self.assertEqual(sampling_data.get("max_output_tokens"), 16384)
        thinking_cfg = sampling_data.get("thinking_config", {})
        self.assertEqual(thinking_cfg.get("thinking_budget"), 4096)
        self.assertTrue(thinking_cfg.get("include_thoughts"))

        # 4. System prompt synchronized with 45 calls / 7 minutes, Call-12 deadline, [JOURNAL] rule, Compound Turn-1 search, and Two-Stage Pytest Verification
        prompt_text = (self.submission_dir / "prompts" / "system.md").read_text(encoding="utf-8")
        self.assertIn("**45 tool calls** and **7 minutes**", prompt_text)
        self.assertIn("By your 12th tool call, you MUST have called `edit_file`", prompt_text)
        self.assertIn("[JOURNAL | Target: <file:lines> | Cause: <1-line root cause> | Test: <pytest target> | Phase: <Locate/Edit/Verify>]", prompt_text)
        
        # Compound Turn-1 Search (Source + Tests in 1 Call)
        compound_search_cmd = 'rg -n "<symbol_or_keyword>" --glob "*.py" --glob "!tests/*" && rg -l "<symbol_or_keyword>" tests/'
        self.assertIn(compound_search_cmd, prompt_text)

        # Context-expansion recovery on edit_file mismatch
        self.assertIn("read_file", prompt_text)
        self.assertIn("5 extra surrounding lines", prompt_text)
        self.assertIn("capture a unique anchor block before retrying `edit_file`", prompt_text)

        # Two-Stage Pytest Verification
        self.assertIn('pytest <path/to/test_file.py> -k "<test_name>" --tb=short -q --no-header', prompt_text)
        self.assertIn('pytest <path/to/test_file.py> --tb=short -q --no-header', prompt_text)
        self.assertIn("sibling tests in the same module", prompt_text)

        # Refinement Loop and error handling
        self.assertIn("Post-Edit Refinement Loop (Calls 12–44)", prompt_text)
        self.assertIn("SyntaxError", prompt_text)
        self.assertIn("TypeError", prompt_text)
        self.assertNotIn("get_code_neighbors", prompt_text)

        # Strictly 0 curly braces
        self.assertNotIn("{", prompt_text)
        self.assertNotIn("}", prompt_text)

        # Cross-file consistency validator passes
        validate_cross_file_consistency(agent_data, eval_data, prompt_text)

    def test_cross_file_budget_and_tool_consistency(self):
        """Verify cross-file consistency validator enforces sync between eval_config, agent.yaml, and system.md."""
        agent_cfg = {"tools": ["run_command", "read_file", "edit_file", "write_file", "get_status", "submit_patch"]}
        eval_cfg = {"evaluation": {"max_tool_calls": 45, "max_time_minutes": 7}}
        valid_prompt = (
            "45 tool calls and 7 minutes budget.\n"
            "By call 12, use edit_file."
        )

        # 1. Valid configuration passes
        validate_cross_file_consistency(agent_cfg, eval_cfg, valid_prompt)

        # Also works with hyphenated patterns
        hyphen_prompt = "45-tool-call and 7-minute budget."
        validate_cross_file_consistency(agent_cfg, eval_cfg, hyphen_prompt)

        # 2. Mismatched tool calls raises ValueError
        bad_calls_eval = {"evaluation": {"max_tool_calls": 26, "max_time_minutes": 7}}
        with self.assertRaises(ValueError) as ctx:
            validate_cross_file_consistency(agent_cfg, bad_calls_eval, valid_prompt)
        self.assertIn("max_tool_calls (26) not found in system prompt", str(ctx.exception))

        # 3. Mismatched time minutes raises ValueError
        bad_time_eval = {"evaluation": {"max_tool_calls": 45, "max_time_minutes": 8}}
        with self.assertRaises(ValueError) as ctx:
            validate_cross_file_consistency(agent_cfg, bad_time_eval, valid_prompt)
        self.assertIn("max_time_minutes (8) not found in system prompt", str(ctx.exception))

        # 4. Undeclared get_code_neighbors in prompt raises ValueError
        undeclared_prompt = valid_prompt + "\nUse get_code_neighbors to inspect symbols."
        with self.assertRaises(ValueError) as ctx:
            validate_cross_file_consistency(agent_cfg, eval_cfg, undeclared_prompt)
        self.assertIn("'get_code_neighbors' referenced in system prompt but not declared in agent.yaml", str(ctx.exception))

        # If get_code_neighbors IS declared, it passes
        agent_with_neighbors = {"tools": agent_cfg["tools"] + ["get_code_neighbors"]}
        validate_cross_file_consistency(agent_with_neighbors, eval_cfg, undeclared_prompt)

    def test_reverted_v1_5_prompt_invariants(self):
        """Verify prompts/system.md is restored to exact v1.5 prompt with zero prompt bloat and zero pre-submit gates."""
        prompt_path = self.submission_dir / "prompts" / "system.md"
        prompt_text = prompt_path.read_text(encoding="utf-8")

        # 1. Strictly ZERO curly braces anywhere in prompts/system.md
        self.assertNotIn("{", prompt_text, "Found '{' in system.md")
        self.assertNotIn("}", prompt_text, "Found '}' in system.md")
        validate_prompt_template_safety(prompt_text)

        # 2. Reverted v1.6 prompt bloat: zero hardcoded repo filename lists (avoiding filename anchoring bias)
        self.assertNotIn("AsyncClient", prompt_text)
        self.assertNotIn("httpx/_client.py", prompt_text)
        self.assertNotIn("src/requests/", prompt_text)
        self.assertNotIn("fastapi/routing.py", prompt_text)
        self.assertNotIn("rich/console.py", prompt_text)

        # 3. Reverted v1.6 pre-submit gate and recovery bloat (avoiding turn starvation / delayed submission)
        self.assertNotIn("py_compile", prompt_text)
        self.assertNotIn("git status -s", prompt_text)
        self.assertNotIn("IndentationError", prompt_text)
        self.assertNotIn("FileEditError", prompt_text)

    def test_prompt_contains_no_unsafe_curly_braces(self):
        """Verify prompt templates contain zero unsafe curly braces that could trigger ADK interpolation errors."""
        system_prompt_path = self.submission_dir / "prompts" / "system.md"
        system_prompt_text = system_prompt_path.read_text(encoding="utf-8")

        # In system.md, we enforce ZERO curly braces anywhere
        self.assertNotIn("{", system_prompt_text, "Found '{' in system.md prompt template")
        self.assertNotIn("}", system_prompt_text, "Found '}' in system.md prompt template")

        # Verify validator passes on current prompts
        validate_prompt_template_safety(system_prompt_text)

        analyzer_prompt_path = self.submission_dir / "prompts" / "analyzer.md"
        if analyzer_prompt_path.exists():
            analyzer_prompt_text = analyzer_prompt_path.read_text(encoding="utf-8")
            validate_prompt_template_safety(analyzer_prompt_text)

        # Verify allowed placeholders pass
        allowed_sample = "Fix defect for {problem_description} considering hints {hints}."
        validate_prompt_template_safety(allowed_sample)

        # Verify dangerous/unintended interpolation patterns raise ValueError
        unsafe_samples = [
            'f"{n.lineno}: {type(n).__name__}"',
            "function() { return 1; }",
            "dict(a={some_key})",
            "Unclosed {brace",
            "Single closing brace}",
        ]
        for unsafe in unsafe_samples:
            with self.assertRaises(ValueError):
                validate_prompt_template_safety(unsafe)

    def test_build_submission_with_declared_skills_and_subagents(self):
        """Verify skills and subagents are packaged when explicitly declared in agent.yaml."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_sub_dir = Path(temp_dir) / "kaggle_submission"
            shutil.copytree(self.submission_dir, temp_sub_dir)

            # Re-enable skills and subagents in agent.yaml
            multi_agent_yaml = f"""name: gemma4_multi
model: {REQUIRED_MODEL}
instruction: !include prompts/system.md
tools:
  - run_command
  - read_file
  - edit_file
  - agent_tool:
      config_path: sub_agents/code_analyzer.yaml
skills:
  - skills/ast_surgeon
generate_content_config: !include configs/sampling.yaml
"""
            (temp_sub_dir / "agent.yaml").write_text(multi_agent_yaml, encoding="utf-8")

            output_zip = Path(temp_dir) / "multi_submission.zip"
            built_path = build_submission(
                repo_root=self.repo_root,
                submission_dir=temp_sub_dir,
                output_zip=output_zip,
            )

            with zipfile.ZipFile(built_path, "r") as zf:
                namelist = zf.namelist()
                self.assertIn("skills/ast_surgeon/SKILL.md", namelist)
                self.assertIn("skills/ast_surgeon/scripts/stream_parser.py", namelist)
                self.assertIn("skills/ast_surgeon/scripts/ast_navigator.py", namelist)
                self.assertIn("sub_agents/code_analyzer.yaml", namelist)
                self.assertIn("prompts/analyzer.md", namelist)

    def test_include_target_resolution(self):
        """Verify !include directive resolves existing files and rejects missing ones."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            prompt_file = temp_path / "prompt.md"
            prompt_file.write_text("System instructions here", encoding="utf-8")

            # Valid include
            yaml_valid = temp_path / "valid.yaml"
            yaml_valid.write_text("instruction: !include prompt.md\n", encoding="utf-8")
            loaded = load_yaml_with_includes(yaml_valid)
            self.assertEqual(loaded.get("instruction"), "System instructions here")

            # Invalid include pointing to missing file
            yaml_invalid = temp_path / "invalid.yaml"
            yaml_invalid.write_text("instruction: !include nonexistent.md\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_yaml_with_includes(yaml_invalid)
            self.assertIn("does not exist", str(ctx.exception))

    def test_eval_config_validation(self):
        """Verify eval_config.yaml structure and required fields."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            eval_yaml = temp_path / "eval_config.yaml"

            # Valid v1.2 config
            eval_yaml.write_text(
                "evaluation:\n  timeout_seconds: 240\n  max_tool_calls: 28\n  max_time_minutes: 8\n  max_turns: 40\n",
                encoding="utf-8",
            )
            validate_eval_config(eval_yaml)

            # Missing required field
            eval_yaml.write_text("evaluation:\n  timeout_seconds: 240\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                validate_eval_config(eval_yaml)
            self.assertIn("missing evaluation keys", str(ctx.exception))

    def test_sampling_config_rejects_max_turns(self):
        """Verify configs/sampling.yaml rejects max_turns."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            sampling_yaml = temp_path / "sampling.yaml"
            sampling_yaml.write_text(
                "temperature: 1.0\nmax_turns: 40\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                validate_sampling_config(sampling_yaml)
            self.assertIn("max_turns", str(ctx.exception))

    def test_validator_rejects_invalid_model_in_agent_yaml(self):
        """Verify ValueError is raised if agent.yaml specifies an invalid model."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            shutil.copytree(self.submission_dir, temp_path / "submission")
            sub_dir = temp_path / "submission"

            agent_yaml = sub_dir / "agent.yaml"
            agent_yaml.write_text(
                "name: test_agent\nmodel: gemma-2-9b-it\n",
                encoding="utf-8",
            )

            with self.assertRaises(ValueError) as ctx:
                validate_submission_bundle(sub_dir)
            self.assertIn(REQUIRED_MODEL, str(ctx.exception))

    def test_validator_rejects_invalid_model_in_subagent_yaml(self):
        """Verify ValueError is raised if any sub_agents/*.yaml specifies an invalid model."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            shutil.copytree(self.submission_dir, temp_path / "submission")
            sub_dir = temp_path / "submission"

            analyzer_yaml = sub_dir / "sub_agents" / "code_analyzer.yaml"
            analyzer_yaml.write_text(
                "name: code_analyzer_agent\nmodel: gemma-4-12b-it\n",
                encoding="utf-8",
            )

            with self.assertRaises(ValueError) as ctx:
                validate_submission_bundle(sub_dir)
            self.assertIn(REQUIRED_MODEL, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
