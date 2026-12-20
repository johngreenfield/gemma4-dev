"""
Unit tests for scripts/ast_navigator.py (Hybrid Ripgrep + AST Localization).
Decoupled from archive/competition/fixtures/ using inline graphs and tmp_path workspaces.
"""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ast_navigator import (
    extract_candidate_symbols,
    format_surgical_briefing,
    localize_workspace,
    outline_python_file,
    resolve_nodes_in_graph,
    search_workspace,
)


INLINE_MOCK_GRAPH = {
    "nodes": [
        {
            "id": "fastapi.routing:APIRoute",
            "name": "APIRoute",
            "file": "fastapi/routing.py",
            "line": 120,
            "type": "ClassDef",
            "text": "class APIRoute(Route):\n    def get_route_handler(self):\n        return handler",
        },
        {
            "id": "fastapi.routing:APIRoute.get_route_handler",
            "name": "get_route_handler",
            "file": "fastapi/routing.py",
            "line": 145,
            "type": "FunctionDef",
            "text": "def get_route_handler(self):\n    return _prepare_response_content(self)",
        },
        {
            "id": "app.services:UserService",
            "name": "UserService",
            "file": "app/services.py",
            "line": 10,
            "type": "ClassDef",
            "text": "class UserService:\n    def get_user(self, uid):\n        return uid",
        },
    ],
    "edges": [
        {
            "source": "fastapi.routing:APIRoute.get_route_handler",
            "target": "fastapi.routing:APIRoute",
            "type": "calls",
        }
    ],
}


class TestAstNavigator(unittest.TestCase):
    def test_extract_candidate_symbols(self):
        problem = (
            "Fix `APIRoute.get_route_handler` when returning None in "
            "docs_src/tutorial001.py. The issue occurs in _prepare_response_content "
            "when using Depends(get_current_user) and HTTPException."
        )
        symbols = extract_candidate_symbols(problem)

        for expected in [
            "APIRoute.get_route_handler",
            "APIRoute",
            "get_route_handler",
            "docs_src/tutorial001.py",
            "tutorial001",
            "_prepare_response_content",
            "Depends",
            "get_current_user",
            "HTTPException",
        ]:
            self.assertIn(expected, symbols)

        lower_syms = [s.lower() for s in symbols]
        self.assertNotIn("the", lower_syms)
        self.assertNotIn("when", lower_syms)
        self.assertNotIn("in", lower_syms)

    def test_extract_candidate_symbols_advanced(self):
        problem = (
            "Fix underscore headers when `convert_underscores=True` in fastapi/routing.py. "
            "Also add support for `@app.vibe()` and handle `NetrcParseError` when "
            "calling `get_proxy(no_proxy='localhost')` with soft_wrap=True."
        )
        symbols = extract_candidate_symbols(problem)
        for expected in [
            "convert_underscores=True",
            "convert_underscores",
            "fastapi/routing.py",
            "fastapi.routing",
            "routing",
            "@app.vibe",
            "app.vibe",
            "vibe",
            "NetrcParseError",
            "get_proxy",
            "soft_wrap",
            "localhost",
        ]:
            self.assertIn(expected, symbols)

    def test_resolve_nodes_inline_graph(self):
        resolved = resolve_nodes_in_graph(INLINE_MOCK_GRAPH, ["APIRoute"], top_k=5)
        self.assertGreaterEqual(len(resolved), 1)
        node_ids = [n["id"] for n in resolved]
        self.assertIn("fastapi.routing:APIRoute", node_ids)

        api_route_node = next(n for n in resolved if n["id"] == "fastapi.routing:APIRoute")
        self.assertIn("fastapi.routing:APIRoute.get_route_handler", api_route_node["callers"])

    def test_resolve_nodes_hybrid_bm25_source_text(self):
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
        graph_with_tests = {
            "nodes": [
                {
                    "id": "tests.test_routing.test_api_route",
                    "name": "test_api_route",
                    "file": "tests/test_routing.py",
                    "text": "def test_api_route():\n    assert APIRoute()",
                },
                {
                    "id": "fastapi.routing.APIRoute",
                    "name": "APIRoute",
                    "file": "fastapi/routing.py",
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
        resolved = resolve_nodes_in_graph(INLINE_MOCK_GRAPH, ["APIRoute", "UserService"], top_k=5)
        briefing = format_surgical_briefing(resolved)
        self.assertIn("## AST Surgical Navigation Briefing", briefing)
        self.assertIn("Callers (Incoming)", briefing)
        self.assertIn("Callees (Outgoing)", briefing)
        self.assertLess(len(briefing.splitlines()), 120)

    def test_live_workspace_outline_and_hybrid_localization(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            (ws / "pkg").mkdir()
            (ws / "tests").mkdir()

            mod_file = ws / "pkg" / "headers.py"
            mod_file.write_text(
                "class HeaderParser:\n"
                "    def parse_sse_field(self, value: str) -> str:\n"
                "        if '\\n' in value:\n"
                "            raise ValueError('SSE field must be single line')\n"
                "        return value.strip()\n",
                encoding="utf-8",
            )
            test_file = ws / "tests" / "test_headers.py"
            test_file.write_text(
                "from pkg.headers import HeaderParser\n\n"
                "def test_parse_sse_field():\n"
                "    assert HeaderParser().parse_sse_field('ok') == 'ok'\n",
                encoding="utf-8",
            )

            # 1. AST outline
            outline = outline_python_file(mod_file)
            qualnames = [e["qualname"] for e in outline]
            self.assertIn("HeaderParser", qualnames)
            self.assertIn("HeaderParser.parse_sse_field", qualnames)

            # 2. Pure Python fallback search (prefer_rg=False)
            search_py = search_workspace(ws, "parse_sse_field", prefer_rg=False)
            self.assertEqual(search_py["backend"], "python")
            self.assertEqual(len(search_py["impl_hits"]), 1)
            self.assertEqual(search_py["impl_hits"][0]["file"], "pkg/headers.py")
            self.assertIn("tests/test_headers.py", search_py["test_files"])

            # 3. End-to-end live localization
            loc = localize_workspace(
                ws,
                problem="Fix `parse_sse_field` in HeaderParser to reject carriage returns",
                top_k=3,
                prefer_rg=False,
            )
            self.assertGreaterEqual(len(loc["resolved"]), 1)
            self.assertEqual(loc["resolved"][0]["file"], "pkg/headers.py")
            self.assertIn("tests/test_headers.py", loc["test_files"])

    def test_rg_option_injection_prevented_for_leading_hyphen_queries(self):
        """Leading-hyphen patterns like --pre=echo or -e must be passed via -e <pat> -- ."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            (ws / "sample.py").write_text("FLAG = '--pre=echo'\nOPT = '-e'\n", encoding="utf-8")

            captured_cmds = []

            def fake_run(cmd, **kwargs):
                captured_cmds.append(cmd)
                res = mock.MagicMock()
                res.returncode = 0
                res.stdout = "sample.py:1:FLAG = '--pre=echo'\n"
                return res

            with mock.patch("scripts.ast_navigator.shutil.which", return_value="/usr/bin/rg"):
                with mock.patch("scripts.ast_navigator.subprocess.run", side_effect=fake_run):
                    for payload in ["--pre=echo", "-e"]:
                        out = search_workspace(ws, payload, prefer_rg=True)
                        self.assertEqual(out["backend"], "rg")

            self.assertEqual(len(captured_cmds), 2)
            for cmd, payload in zip(captured_cmds, ["--pre=echo", "-e"]):
                self.assertEqual(cmd[-4:], ["-e", payload, "--", "."])

            # Python fallback also treats leading-hyphen patterns strictly as search data
            py_res = search_workspace(ws, "--pre=echo", literal=True, prefer_rg=False)
            self.assertEqual(py_res["backend"], "python")
            self.assertEqual(len(py_res["impl_hits"]), 1)
            self.assertEqual(py_res["impl_hits"][0]["file"], "sample.py")


if __name__ == "__main__":
    unittest.main()
