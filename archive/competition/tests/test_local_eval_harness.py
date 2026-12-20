"""
Unit tests for Local Evaluation Harness (scripts/local_eval_harness.py).
"""

import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from scripts.local_eval_harness import (
    evaluate_ast_localization_on_task,
    extract_patch_target_files,
    extract_patch_target_symbols,
    resolve_graph_path,
    resolve_graphs_dir,
    resolve_tasks_file,
    run_benchmark,
)


class TestLocalEvalHarness(unittest.TestCase):
    def setUp(self):
        self.repo_root = REPO_ROOT
        self.sample_tasks_path = self.repo_root / "fixtures" / "sample_tasks.jsonl"
        self.sample_graph_path = self.repo_root / "fixtures" / "sample_ast_graph.json"

        with self.sample_graph_path.open("r", encoding="utf-8") as f:
            self.sample_graph = json.load(f)

        self.sample_tasks = []
        with self.sample_tasks_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.sample_tasks.append(json.loads(line.strip()))

    def test_extract_patch_target_files_various_diff_formats(self):
        """Test extraction of modified files across standard, added, and deleted git diffs."""
        patch_text = (
            "diff --git a/fastapi/routing.py b/fastapi/routing.py\n"
            "--- a/fastapi/routing.py\n"
            "+++ b/fastapi/routing.py\n"
            "@@ -45,6 +45,7 @@ class APIRoute:\n"
            "--- /dev/null\n"
            "+++ b/fastapi/new_module.py\n"
            "@@ -0,0 +1,10 @@\n"
            "--- a/fastapi/deprecated.py\n"
            "+++ /dev/null\n"
        )
        files = extract_patch_target_files(patch_text)
        self.assertIn("fastapi/routing.py", files)
        self.assertIn("fastapi/new_module.py", files)
        self.assertIn("fastapi/deprecated.py", files)
        self.assertNotIn("/dev/null", files)

        # Empty patch
        self.assertEqual(extract_patch_target_files(""), [])

    def test_extract_patch_target_symbols(self):
        """Test extracting class and function symbols from hunk headers and modified lines."""
        patch_text = (
            "@@ -33,10 +33,20 @@ class EventSourceResponse(StreamingResponse):\n"
            "     media_type = 'text/event-stream'\n"
            "-def _check_id_no_null(v: str | None) -> str | None:\n"
            "+def _check_single_line(v: str | None, field_name: str) -> str | None:\n"
            "+class NewHandler(BaseHandler):\n"
        )
        symbols = extract_patch_target_symbols(patch_text)
        self.assertIn("EventSourceResponse", symbols)
        self.assertIn("_check_id_no_null", symbols)
        self.assertIn("_check_single_line", symbols)
        self.assertIn("NewHandler", symbols)

        # Empty patch
        self.assertEqual(extract_patch_target_symbols(""), [])

    def test_evaluate_ast_localization_mock(self):
        """Test AST localization evaluation on fixtures/sample_tasks and sample graph."""
        self.assertGreaterEqual(len(self.sample_tasks), 1)
        base_task = self.sample_tasks[0]

        # 1. Unmodified fixture task without patch
        res_raw = evaluate_ast_localization_on_task(base_task, self.sample_graph, top_k=5)
        self.assertEqual(res_raw["instance_id"], base_task["instance_id"])
        self.assertEqual(res_raw["ground_truth_files"], [])
        self.assertFalse(res_raw["hit"])
        self.assertGreaterEqual(res_raw["elapsed_ms"], 0.0)

        # 2. Targeted task with problem statement referencing APIRoute and patch on fastapi/routing.py
        task_with_patch = dict(base_task)
        task_with_patch["problem_statement"] = (
            "Fix `APIRoute.get_route_handler` in fastapi/routing.py when returning None."
        )
        task_with_patch["patch"] = (
            "--- a/fastapi/routing.py\n"
            "+++ b/fastapi/routing.py\n"
            "@@ -45,5 +45,6 @@ class APIRoute(routing.BaseRoute):\n"
        )

        result = evaluate_ast_localization_on_task(task_with_patch, self.sample_graph, top_k=5)

        self.assertEqual(result["instance_id"], base_task["instance_id"])
        self.assertEqual(result["ground_truth_files"], ["fastapi/routing.py"])
        self.assertIn("APIRoute", result["candidate_symbols"])
        self.assertIn("fastapi.routing:APIRoute", result["resolved_node_ids"])
        self.assertIsInstance(result["hit"], bool)
        self.assertTrue(result["hit"])
        self.assertGreaterEqual(result["elapsed_ms"], 0.0)

    def test_live_data_first_3_tasks(self):
        """Live verification on first 3 tasks in data/tasks.jsonl if dataset exists."""
        data_tasks_path = self.repo_root / "data" / "tasks.jsonl"
        graphs_dir = self.repo_root / "data" / "graphs"

        if not data_tasks_path.exists() or not graphs_dir.exists():
            self.skipTest("Competition data/ dataset not found on disk.")

        tasks = []
        with open(data_tasks_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    tasks.append(json.loads(line.strip()))
                if len(tasks) >= 3:
                    break

        self.assertGreaterEqual(len(tasks), 1)

        for task in tasks:
            graph_path = resolve_graph_path(task, graphs_dir)
            self.assertIsNotNone(graph_path, f"Graph not found for {task.get('instance_id')}")
            self.assertTrue(graph_path.exists())

            with open(graph_path, "r", encoding="utf-8") as gf:
                graph_data = json.load(gf)

            result = evaluate_ast_localization_on_task(task, graph_data, top_k=10)

            self.assertIn("instance_id", result)
            self.assertIn("hit", result)
            self.assertIn("elapsed_ms", result)
            self.assertLess(
                result["elapsed_ms"],
                5000.0,
                f"Task {task.get('instance_id')} localization exceeded 5000ms ({result['elapsed_ms']}ms)",
            )


if __name__ == "__main__":
    unittest.main()
