"""
Unit tests for the AST Navigator tool (v2 Hybrid AST Scorer).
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

from scripts.ast_navigator import (
    extract_candidate_symbols,
    format_surgical_briefing,
    resolve_nodes_in_graph,
)


class TestAstNavigator(unittest.TestCase):
    def setUp(self):
        self.repo_root = REPO_ROOT
        self.mock_graph_path = self.repo_root / "fixtures" / "sample_ast_graph.json"
        with self.mock_graph_path.open("r", encoding="utf-8") as f:
            self.mock_graph = json.load(f)

    def test_extract_candidate_symbols(self):
        """Verify extraction of Python identifiers, dotted paths, and file paths."""
        problem = (
            "Fix `APIRoute.get_route_handler` when returning None in "
            "docs_src/tutorial001.py. The issue occurs in _prepare_response_content "
            "when using Depends(get_current_user) and HTTPException."
        )
        symbols = extract_candidate_symbols(problem)

        self.assertIn("APIRoute.get_route_handler", symbols)
        self.assertIn("APIRoute", symbols)
        self.assertIn("get_route_handler", symbols)
        self.assertIn("docs_src/tutorial001.py", symbols)
        self.assertIn("tutorial001", symbols)
        self.assertIn("_prepare_response_content", symbols)
        self.assertIn("Depends", symbols)
        self.assertIn("get_current_user", symbols)
        self.assertIn("HTTPException", symbols)

        # Stop words should not be present
        self.assertNotIn("the", [s.lower() for s in symbols])
        self.assertNotIn("when", [s.lower() for s in symbols])
        self.assertNotIn("in", [s.lower() for s in symbols])

    def test_extract_candidate_symbols_advanced(self):
        """Verify extraction of backtick assignments, decorators, errors, and parameters."""
        problem = (
            "Fix underscore headers when `convert_underscores=True` in fastapi/routing.py. "
            "Also add support for `@app.vibe()` and handle `NetrcParseError` when "
            "calling `get_proxy(no_proxy='localhost')` with soft_wrap=True."
        )
        symbols = extract_candidate_symbols(problem)

        self.assertIn("convert_underscores=True", symbols)
        self.assertIn("convert_underscores", symbols)
        self.assertIn("fastapi/routing.py", symbols)
        self.assertIn("fastapi.routing", symbols)
        self.assertIn("routing", symbols)
        self.assertIn("@app.vibe", symbols)
        self.assertIn("app.vibe", symbols)
        self.assertIn("vibe", symbols)
        self.assertIn("NetrcParseError", symbols)
        self.assertIn("get_proxy", symbols)
        self.assertIn("soft_wrap", symbols)
        self.assertIn("localhost", symbols)

    def test_resolve_nodes_mock_graph(self):
        """Verify 4-tier node resolution and 1-hop calls neighbors on mock graph."""
        query = ["APIRoute"]
        resolved = resolve_nodes_in_graph(self.mock_graph, query, top_k=5)

        self.assertGreaterEqual(len(resolved), 1)
        node_ids = [n["id"] for n in resolved]
        self.assertIn("fastapi.routing:APIRoute", node_ids)

        api_route_node = next(n for n in resolved if n["id"] == "fastapi.routing:APIRoute")
        self.assertIn("fastapi.routing:APIRoute.get_route_handler", api_route_node["callers"])

    def test_resolve_nodes_hybrid_bm25_source_text(self):
        """Verify rare-token source text matching identifies node by function body content."""
        custom_graph = {
            "nodes": [
                {
                    "id": "app.utils.request_params_to_args",
                    "name": "request_params_to_args",
                    "text": "def request_params_to_args(req):\n    if convert_underscores:\n        return clean_headers()",
                },
                {
                    "id": "app.utils.other_func",
                    "name": "other_func",
                    "text": "def other_func():\n    return 42",
                },
            ],
            "edges": [],
        }
        resolved = resolve_nodes_in_graph(custom_graph, ["convert_underscores"], top_k=2)
        self.assertGreaterEqual(len(resolved), 1)
        self.assertEqual(resolved[0]["id"], "app.utils.request_params_to_args")

    def test_resolve_nodes_implementation_priority_over_tests(self):
        """Verify implementation nodes are ranked before test nodes."""
        graph_with_tests = {
            "nodes": [
                {
                    "id": "tests.test_routing.test_api_route",
                    "name": "test_api_route",
                    "text": "def test_api_route():\n    assert APIRoute()",
                },
                {
                    "id": "fastapi.routing.APIRoute",
                    "name": "APIRoute",
                    "text": "class APIRoute:\n    pass",
                },
            ],
            "edges": [],
        }
        resolved = resolve_nodes_in_graph(graph_with_tests, ["APIRoute"], top_k=2)
        self.assertEqual(len(resolved), 2)
        self.assertEqual(resolved[0]["id"], "fastapi.routing.APIRoute")
        self.assertEqual(resolved[1]["id"], "tests.test_routing.test_api_route")

    def test_format_surgical_briefing(self):
        """Verify markdown output constraints and structure."""
        query = ["APIRoute", "UserService"]
        resolved = resolve_nodes_in_graph(self.mock_graph, query, top_k=5)
        briefing = format_surgical_briefing(resolved)

        self.assertIn("## AST Surgical Navigation Briefing", briefing)
        self.assertIn("Callers (Incoming)", briefing)
        self.assertIn("Callees (Outgoing)", briefing)
        self.assertLess(len(briefing.splitlines()), 120)

    def test_real_fastapi_graph_if_present(self):
        """Fast verification on real competition graph fixture if present."""
        fixtures_dir = self.repo_root / "fixtures"
        real_graphs = list(fixtures_dir.glob("fastapi_*.json"))
        if not real_graphs:
            self.skipTest("No real fastapi_*.json fixture found on disk.")

        real_graph_path = real_graphs[0]
        with real_graph_path.open("r", encoding="utf-8") as f:
            real_graph = json.load(f)

        query = ["fastapi.routing.APIRoute"]
        resolved = resolve_nodes_in_graph(real_graph, query, top_k=3)

        self.assertGreater(len(resolved), 0)
        self.assertEqual(resolved[0]["id"], "fastapi.routing.APIRoute")
        self.assertIsInstance(resolved[0]["callers"], list)
        self.assertIsInstance(resolved[0]["callees"], list)
        self.assertGreater(len(resolved[0]["callers"]), 0)


if __name__ == "__main__":
    unittest.main()
