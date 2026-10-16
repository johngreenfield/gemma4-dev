"""
Unit tests for the Kaggle ADK Submission Packager.
"""

from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_kaggle_submission import (
    REQUIRED_MODEL,
    build_submission,
    normalize_line_endings,
    validate_model_declarations,
    validate_yaml_model,
)


class TestBuildKaggleSubmission(unittest.TestCase):
    def setUp(self):
        self.repo_root = Path(__file__).resolve().parent.parent
        self.submission_dir = self.repo_root / "kaggle_submission"

    def test_normalize_line_endings(self):
        """Verify Windows CRLF is cleanly converted to Unix LF."""
        crlf_bytes = b"def test():\r\n    return 42\r\n"
        expected = b"def test():\n    return 42\n"
        self.assertEqual(normalize_line_endings(crlf_bytes), expected)

        # Check idempotency on already LF bytes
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
                    "configs/sampling.yaml",
                    "prompts/system.md",
                    "skills/ast_surgeon/SKILL.md",
                    "skills/ast_surgeon/scripts/stream_parser.py",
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

    def test_validator_rejects_invalid_model_in_agent_yaml(self):
        """Verify ValueError is raised if agent.yaml specifies an invalid model."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_sub_dir = Path(temp_dir) / "kaggle_submission"
            temp_sub_dir.mkdir(parents=True)

            agent_yaml = temp_sub_dir / "agent.yaml"
            agent_yaml.write_text(
                "name: test_agent\nmodel: gemma-2-9b-it\n",
                encoding="utf-8",
            )

            with self.assertRaises(ValueError) as ctx:
                validate_model_declarations(temp_sub_dir)
            self.assertIn(REQUIRED_MODEL, str(ctx.exception))

            with self.assertRaises(ValueError):
                build_submission(
                    repo_root=self.repo_root,
                    submission_dir=temp_sub_dir,
                    output_zip=Path(temp_dir) / "fail.zip",
                )

    def test_validator_rejects_invalid_model_in_subagent_yaml(self):
        """Verify ValueError is raised if any sub_agents/*.yaml specifies an invalid model."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_sub_dir = Path(temp_dir) / "kaggle_submission"
            temp_sub_dir.mkdir(parents=True)

            agent_yaml = temp_sub_dir / "agent.yaml"
            agent_yaml.write_text(
                f"name: test_agent\nmodel: {REQUIRED_MODEL}\n",
                encoding="utf-8",
            )

            sub_dir = temp_sub_dir / "sub_agents"
            sub_dir.mkdir()
            sub_agent_yaml = sub_dir / "planner.yaml"
            sub_agent_yaml.write_text(
                "name: planner\nmodel: gemma-4-12b-it\n",
                encoding="utf-8",
            )

            with self.assertRaises(ValueError) as ctx:
                validate_model_declarations(temp_sub_dir)
            self.assertIn(REQUIRED_MODEL, str(ctx.exception))

    def test_validator_rejects_missing_model(self):
        """Verify ValueError is raised if the model attribute is absent."""
        with tempfile.TemporaryDirectory() as temp_dir:
            yaml_path = Path(temp_dir) / "invalid.yaml"
            yaml_path.write_text("name: no_model_agent\n", encoding="utf-8")

            with self.assertRaises(ValueError):
                validate_yaml_model(yaml_path)


if __name__ == "__main__":
    unittest.main()
