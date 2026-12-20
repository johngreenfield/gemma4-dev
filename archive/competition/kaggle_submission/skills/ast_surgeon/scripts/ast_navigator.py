"""
AST Navigator for SWE-Gemma 4 AST Surgeon.

Navigates codebase AST multigraphs, resolves candidate symbols from bug reports
using 4-tier matching, inspects 1-hop caller/callee relationships, and formats
surgical briefing reports for autonomous agent localization.
"""

import argparse
import ast
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

STOP_WORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "at",
    "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such", "no", "nor", "not", "only", "own",
    "same", "so", "than", "too", "very", "can", "will", "just", "don",
    "should", "now", "issue", "bug", "error", "fail", "test", "tests",
    "code", "file", "line", "fix", "please", "help", "expected", "actual",
    "problem", "using", "work", "works", "fastapi", "python",
}


def extract_candidate_symbols(problem_statement: str) -> List[str]:
    """
    Extracts Python identifiers, dotted paths, file paths, and camelCase/snake_case
    symbols from a raw problem statement text.
    """
    if not problem_statement:
        return []

    candidates: List[str] = []
    seen: Set[str] = set()

    def add_candidate(cand: str):
        cleaned = cand.strip().strip("'\"`()[]{},:;*<>")
        cleaned = re.sub(r"\.+$", "", cleaned)
        if not cleaned or len(cleaned) < 2:
            return
        if cleaned.lower() in STOP_WORDS:
            return
        if cleaned.isdigit():
            return
        if cleaned not in seen:
            seen.add(cleaned)
            candidates.append(cleaned)

    # 1. Backtick code spans: `...`
    for match in re.findall(r"`([^`]+)`", problem_statement):
        match_clean = match.strip()
        add_candidate(match_clean)
        if "/" in match_clean or "." in match_clean:
            for sub in re.split(r"[/.]", match_clean):
                add_candidate(sub)

    # 2. File paths (e.g. fastapi/routing.py, docs_src/tutorial001.py)
    for match in re.findall(r"(?:[\w.-]+/)+[\w.-]+\.py", problem_statement):
        add_candidate(match)
        stem = Path(match).stem
        add_candidate(stem)

    # 3. Dotted module/class/func paths: e.g. fastapi.routing.APIRoute or FastAPI.get
    for match in re.findall(r"\b[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)+\b", problem_statement):
        add_candidate(match)

    # 4. Python class names (CamelCase)
    for match in re.findall(r"\b[A-Z][a-zA-Z0-9]*(?:[A-Z][a-zA-Z0-9]*)+\b", problem_statement):
        add_candidate(match)

    # 5. Snake_case identifiers with underscores
    for match in re.findall(r"\b_?[a-zA-Z0-9]+_[a-zA-Z0-9_]+\b", problem_statement):
        add_candidate(match)

    # 6. Any other capitalized identifier (e.g. Depends, HTTPException)
    for match in re.findall(r"\b[A-Z][a-zA-Z0-9_]{2,}\b", problem_statement):
        add_candidate(match)

    return candidates


def resolve_nodes_in_graph(
    graph_data: Dict[str, Any],
    query_symbols: List[str],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Uses 4-tier matching against nodes[*].id and nodes[*].name:
      Tier 1: Exact match (symbol == node_id or symbol == node_name)
      Tier 2: Suffix match after '.' (e.g. .APIRoute or node_id.endswith('.' + symbol))
      Tier 3: Case-insensitive match (symbol.lower() == node_id.lower() or suffix)
      Tier 4: Token overlap / substring containment

    Returns top matching nodes with their id, text (truncated cleanly if huge),
    and 1-hop incoming/outgoing 'calls' neighbors from edges.
    """
    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])

    if not nodes or not query_symbols:
        return []

    # Build caller/callee adjacency for 1-hop calls
    incoming_calls: Dict[str, List[str]] = {}
    outgoing_calls: Dict[str, List[str]] = {}

    for edge in edges:
        edge_type = edge.get("type", "calls")
        if edge_type == "calls":
            src = edge.get("source")
            tgt = edge.get("target")
            if src and tgt:
                incoming_calls.setdefault(tgt, []).append(src)
                outgoing_calls.setdefault(src, []).append(tgt)

    scored_nodes: List[Tuple[float, Dict[str, Any]]] = []

    for node in nodes:
        node_id = str(node.get("id", ""))
        node_name = str(node.get("name", node_id))
        node_id_lower = node_id.lower()
        node_name_lower = node_name.lower()

        id_suffix = re.split(r"[.:]", node_id)[-1]
        name_suffix = re.split(r"[.:]", node_name)[-1]

        best_score = 0.0

        for sym in query_symbols:
            sym_clean = sym.strip()
            sym_lower = sym_clean.lower()
            sym_suffix = re.split(r"[.:]", sym_clean)[-1]

            # Tier 1: Exact match
            if sym_clean == node_id or sym_clean == node_name:
                best_score = max(best_score, 1000.0)
            elif sym_suffix == id_suffix or sym_suffix == name_suffix:
                # Tier 2: Suffix match
                best_score = max(best_score, 500.0)
            elif sym_lower == node_id_lower or sym_lower == node_name_lower:
                # Tier 3: Case-insensitive match
                best_score = max(best_score, 250.0)
            elif sym_lower == id_suffix.lower() or sym_lower == name_suffix.lower():
                best_score = max(best_score, 200.0)
            elif len(sym_lower) >= 3 and (sym_lower in node_id_lower or sym_lower in node_name_lower):
                # Tier 4: Substring / token overlap
                score = 50.0 + (len(sym_lower) / max(len(node_id), 1)) * 50.0
                best_score = max(best_score, score)

        if best_score > 0:
            scored_nodes.append((best_score, node))

    scored_nodes.sort(key=lambda item: (item[0], -len(str(item[1].get("id", "")))), reverse=True)

    results: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    for score, node in scored_nodes:
        nid = str(node.get("id", ""))
        if nid in seen_ids:
            continue
        seen_ids.add(nid)

        raw_text = node.get("text") or ""
        truncated_text = _truncate_text(raw_text, max_chars=1200, max_lines=25)

        callers = sorted(set(incoming_calls.get(nid, [])))
        callees = sorted(set(outgoing_calls.get(nid, [])))

        node_entry = {
            "id": nid,
            "name": node.get("name", nid),
            "file": node.get("file"),
            "line": node.get("line"),
            "type": node.get("type"),
            "score": round(score, 2),
            "text": truncated_text,
            "callers": callers,
            "callees": callees,
        }
        results.append(node_entry)
        if len(results) >= top_k:
            break

    return results


def _truncate_text(text: str, max_chars: int = 1200, max_lines: int = 25) -> str:
    """Truncates large source code snippets cleanly."""
    if not text:
        return ""
    lines = text.splitlines()
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines.append("    # ... [truncated lines]")
    truncated = "\n".join(lines)
    if len(truncated) > max_chars:
        truncated = truncated[:max_chars] + "\n    # ... [truncated characters]"
    return truncated


def format_surgical_briefing(resolved_nodes: List[Dict[str, Any]]) -> str:
    """
    Formats a compact Markdown briefing (< 120 lines) showing the exact symbol ID,
    code snippet, and 1-hop callers/callees.
    """
    if not resolved_nodes:
        return "## AST Surgical Navigation Briefing\n\nNo matching AST symbols found."

    lines: List[str] = [
        "## AST Surgical Navigation Briefing",
        f"Located {len(resolved_nodes)} candidate symbols in AST graph:\n",
    ]

    for i, node in enumerate(resolved_nodes, 1):
        nid = node["id"]
        loc = ""
        if node.get("file"):
            loc = f" (`{node['file']}`"
            if node.get("line"):
                loc += f":{node['line']}"
            loc += ")"

        lines.append(f"### {i}. `{nid}`{loc}")

        callers = node.get("callers", [])
        callees = node.get("callees", [])

        callers_str = ", ".join(f"`{c}`" for c in callers[:4]) if callers else "None"
        if len(callers) > 4:
            callers_str += f" (+{len(callers)-4} more)"
        callees_str = ", ".join(f"`{c}`" for c in callees[:4]) if callees else "None"
        if len(callees) > 4:
            callees_str += f" (+{len(callees)-4} more)"

        lines.append(f"- **Callers (Incoming)**: {callers_str}")
        lines.append(f"- **Callees (Outgoing)**: {callees_str}")

        text = node.get("text", "").strip()
        if text:
            snippet_lines = text.splitlines()[:8]
            if len(text.splitlines()) > 8:
                snippet_lines.append("    # ...")
            lines.append("```python")
            lines.extend(snippet_lines)
            lines.append("```")
        lines.append("")

    briefing = "\n".join(lines).strip()
    briefing_lines = briefing.splitlines()
    if len(briefing_lines) > 120:
        briefing = "\n".join(briefing_lines[:118]) + "\n\n<!-- briefing truncated to 120 lines -->"
    return briefing


def main():
    parser = argparse.ArgumentParser(description="AST Multigraph Navigation Tool for SWE-Gemma 4.")
    parser.add_argument("--graph", type=str, required=True, help="Path to AST graph JSON file")
    parser.add_argument("--problem", type=str, default="", help="Problem statement text")
    parser.add_argument("--symbol", type=str, default="", help="Candidate symbol(s) (comma-separated)")
    parser.add_argument("--top-k", type=int, default=5, help="Max candidate nodes to return")
    parser.add_argument("--json", action="store_true", help="Output raw JSON instead of Markdown")

    args = parser.parse_args()
    graph_path = Path(args.graph)
    if not graph_path.exists():
        print(f"Error: Graph file not found: {graph_path}", file=sys.stderr)
        sys.exit(1)

    with graph_path.open("r", encoding="utf-8") as f:
        graph_data = json.load(f)

    symbols = []
    if args.symbol:
        symbols.extend([s.strip() for s in args.symbol.split(",") if s.strip()])
    if args.problem:
        symbols.extend(extract_candidate_symbols(args.problem))

    seen = set()
    dedup_symbols = []
    for s in symbols:
        if s not in seen:
            seen.add(s)
            dedup_symbols.append(s)

    resolved = resolve_nodes_in_graph(graph_data, dedup_symbols, top_k=args.top_k)

    if args.json:
        print(json.dumps(resolved, indent=2))
    else:
        briefing = format_surgical_briefing(resolved)
        try:
            print(briefing)
        except UnicodeEncodeError:
            print(briefing.encode("utf-8", errors="replace").decode("ascii", errors="replace"))


if __name__ == "__main__":
    main()
