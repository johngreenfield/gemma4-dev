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
    validate_eval_config,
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

    def test_build_submission_structure_and_paths(self):
        """Verify submission.zip generation, member presence, and POSIX path formatting."""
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

                # Required files in submission bundle
                expected_members = [
                    "agent.yaml",
                    "eval_config.yaml",
                    "configs/sampling.yaml",
                    "prompts/system.md",
                    "prompts/analyzer.md",
                    "sub_agents/code_analyzer.yaml",
                    "skills/ast_surgeon/SKILL.md",
                    "skills/ast_surgeon/scripts/stream_parser.py",
                    "skills/ast_surgeon/scripts/ast_navigator.py",
                ]

                for expected in expected_members:
                    self.assertIn(
                        expected,
                        namelist,
                        f"Expected file missing from zip archive: {expected}",
                    )

                # Zero CRLF line endings allowed in any packaged file
                for name in namelist:
                    file_bytes = zf.read(name)
                    self.assertNotIn(
                        b"\r\n",
                        file_bytes,
                        f"CRLF bytes detected in packaged file: {name}",
                    )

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

            # Valid
            eval_yaml.write_text(
                "evaluation:\n  timeout_seconds: 120\n  max_tool_calls: 35\n  max_time_minutes: 5\n  max_turns: 45\n",
                encoding="utf-8",
            )
            validate_eval_config(eval_yaml)

            # Missing required field
            eval_yaml.write_text("evaluation:\n  timeout_seconds: 120\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                validate_eval_config(eval_yaml)
            self.assertIn("missing evaluation keys", str(ctx.exception))

    def test_sampling_config_rejects_max_turns(self):
        """Verify configs/sampling.yaml rejects max_turns."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            sampling_yaml = temp_path / "sampling.yaml"
            sampling_yaml.write_text(
                "temperature: 0.2\nmax_turns: 35\n",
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
