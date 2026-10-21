"""
AST Navigator for SWE-Gemma 4 AST Surgeon.

Navigates codebase AST multigraphs, resolves candidate symbols from bug reports
using Hybrid Symbol + Source-Body BM25/TF-IDF scoring, inspects 1-hop caller/callee
relationships, and formats surgical briefing reports for autonomous agent localization.
Uses strictly the Python standard library.
"""

import argparse
import ast
from collections import Counter, defaultdict
import json
import math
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
    # Issue boilerplate words
    "pull", "request", "pr", "github", "com", "http", "https", "link",
    "discussion", "obvious", "typo", "fixes", "address", "closed",
    "author", "commit", "review", "merge", "description", "disclaimer",
    "created", "reported", "steps", "reproduce", "behavior", "solution",
}


def extract_candidate_symbols(problem_statement: str) -> List[str]:
    """
    Extracts candidate symbols from problem statement:
    1. Explicit file/module paths (e.g. fastapi/routing.py -> fastapi.routing, docs_src/...).
    2. Code backtick spans (`...`), exception/error classes, function/method names, decorator names.
    3. Distinctive code literals, parameter names, and error message substrings.
    """
    if not problem_statement:
        return []

    candidates: List[str] = []
    seen: Set[str] = set()

    def add_candidate(cand: str) -> None:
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
    for match in re.findall(r"`([^`\n]+)`", problem_statement):
        match_clean = match.strip()
        add_candidate(match_clean)
        # If assignment: e.g. convert_underscores=True or key="val"
        if "=" in match_clean:
            parts = match_clean.split("=", 1)
            add_candidate(parts[0].strip())
            add_candidate(parts[1].strip())
        # If function call: e.g. APIRoute.get_route_handler() or app.vibe()
        clean_parens = re.sub(r"\([^)]*\)", "", match_clean).strip()
        if clean_parens and clean_parens != match_clean:
            add_candidate(clean_parens)
        # Split on slashes or dots
        if "/" in match_clean or "." in match_clean:
            for sub in re.split(r"[/.]", match_clean):
                add_candidate(sub)
            if "/" in match_clean:
                as_mod = match_clean.replace("/", ".")
                if as_mod.endswith(".py"):
                    as_mod = as_mod[:-3]
                add_candidate(as_mod)

    # 2. File and module paths (e.g. fastapi/routing.py, docs_src/tutorial001.py, src/requests/sessions.py)
    for match in re.findall(r"(?:[\w.-]+/)+[\w.-]+\.py", problem_statement):
        add_candidate(match)
        as_mod = match.replace("/", ".")[:-3]
        add_candidate(as_mod)
        stem = Path(match).stem
        add_candidate(stem)
        for part in Path(match).parts:
            if part.endswith(".py"):
                part = part[:-3]
            add_candidate(part)

    # 3. Decorator names (@app.vibe, @app.get, @property, @validator)
    for match in re.findall(r"@([a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*)", problem_statement):
        add_candidate(f"@{match}")
        add_candidate(match)
        for part in match.split("."):
            add_candidate(part)

    # 4. Exception / Error classes (e.g. JSONDecodeError, NetrcParseError, HTTPException)
    for match in re.findall(r"\b[A-Z][a-zA-Z0-9_]*(?:Error|Exception|Warning|Fault)\b", problem_statement):
        add_candidate(match)

    # 5. Dotted module/class/func paths: e.g. fastapi.routing.APIRoute or Session.send
    for match in re.findall(r"\b[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)+\b", problem_statement):
        add_candidate(match)
        for part in match.split("."):
            add_candidate(part)

    # 6. Function / method calls: func(...)
    for match in re.findall(r"\b([a-zA-Z_]\w{2,})\s*\(", problem_statement):
        add_candidate(match)

    # 7. Keyword parameters / arguments: param=
    for match in re.findall(r"\b([a-zA-Z_]\w{2,})\s*=", problem_statement):
        add_candidate(match)

    # 8. CamelCase class names
    for match in re.findall(r"\b[A-Z][a-zA-Z0-9]*(?:[A-Z][a-zA-Z0-9]*)+\b", problem_statement):
        add_candidate(match)

    # 9. Snake_case identifiers with underscores
    for match in re.findall(r"\b_?[a-zA-Z0-9]+_[a-zA-Z0-9_]+\b", problem_statement):
        add_candidate(match)

    # 10. Distinctive quoted string literals
    for match in re.findall(r"['\"]([a-zA-Z0-9_.-]{3,})['\"]", problem_statement):
        add_candidate(match)

    # 11. Distinctive code words (lowercase or mixed case words of length >= 4) in first lines
    first_lines = "\n".join(problem_statement.splitlines()[:5])
    for match in re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]{3,}\b", first_lines):
        if match.lower() not in STOP_WORDS:
            add_candidate(match)

    return candidates


def resolve_nodes_in_graph(
    graph_data: Dict[str, Any],
    query_symbols: List[str],
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """
    Hybrid Symbol + Source-Body BM25/TF-IDF Scorer:
      1. Scores nodes[*].id and nodes[*].name with high weight for exact/suffix/module path matches.
      2. Scores nodes[*].text using rare-token inverse document frequency (IDF) across the graph
         so if an issue mentions a parameter, decorator, or error string inside a function body,
         it pinpoints that exact AST node.
      3. Boosts score of nodes connected via 'calls' edges to other high-scoring candidates (1-hop centrality).
      4. Prioritizes implementation source nodes over test helper nodes.

    Returns top matching nodes with their metadata and 1-hop caller/callee neighbors.
    """
    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])

    if not nodes or not query_symbols:
        return []

    # 1. Build caller/callee adjacency for 1-hop calls
    incoming_calls: Dict[str, List[str]] = defaultdict(list)
    outgoing_calls: Dict[str, List[str]] = defaultdict(list)

    for edge in edges:
        edge_type = edge.get("type", "calls")
        if edge_type == "calls":
            src = edge.get("source")
            tgt = edge.get("target")
            if src and tgt:
                incoming_calls[tgt].append(src)
                outgoing_calls[src].append(tgt)

    # 2. Extract query tokens and calculate IDF across node texts
    num_nodes = len(nodes)
    query_tokens: Set[str] = set()
    for s in query_symbols:
        for tok in re.findall(r"[a-zA-Z_]\w*", s):
            tok_low = tok.lower()
            if len(tok_low) >= 2 and tok_low not in STOP_WORDS:
                query_tokens.add(tok_low)

    doc_freq: Dict[str, int] = defaultdict(int)
    node_tokens_map: List[Counter] = []
    node_lens: List[int] = []

    for node in nodes:
        text = node.get("text") or ""
        node_id = str(node.get("id", ""))
        node_name = str(node.get("name", ""))
        full_text = f"{node_id} {node_name} {text}"
        tokens = [t.lower() for t in re.findall(r"[a-zA-Z_]\w*", full_text)]
        counts = Counter(tokens)
        node_tokens_map.append(counts)
        node_lens.append(len(tokens))
        for qtok in query_tokens:
            if qtok in counts:
                doc_freq[qtok] += 1

    avg_dl = sum(node_lens) / max(num_nodes, 1)

    # Compute IDF for query tokens
    idf: Dict[str, float] = {}
    for qtok in query_tokens:
        df = doc_freq[qtok]
        if df == 0:
            idf[qtok] = 0.0
        else:
            idf[qtok] = math.log(1.0 + (num_nodes - df + 0.5) / (df + 0.5))

    # 3. Score nodes: Symbol Matching + Source-Body BM25
    k1 = 1.2
    b = 0.75
    base_scores: Dict[str, float] = {}

    for idx, node in enumerate(nodes):
        nid = str(node.get("id", ""))
        nname = str(node.get("name", nid))
        nid_lower = nid.lower()
        nname_lower = nname.lower()
        id_suffix = re.split(r"[.:]", nid)[-1]
        name_suffix = re.split(r"[.:]", nname)[-1]

        symbol_score = 0.0

        for sym in query_symbols:
            sym_clean = sym.strip()
            sym_lower = sym_clean.lower()
            sym_suffix = re.split(r"[.:]", sym_clean)[-1]

            # Tier 1: Exact match on id or name
            if sym_clean == nid or sym_clean == nname:
                symbol_score = max(symbol_score, 1200.0)
            # Tier 2: Dotted module prefix match
            elif nid.startswith(sym_clean + ".") or nid.startswith(sym_clean + ":") or nid == sym_clean:
                symbol_score = max(symbol_score, 900.0)
            # Tier 3: Suffix match
            elif sym_suffix and (sym_suffix == id_suffix or sym_suffix == name_suffix):
                symbol_score = max(symbol_score, 600.0)
            # Tier 4: Case-insensitive match
            elif sym_lower == nid_lower or sym_lower == nname_lower:
                symbol_score = max(symbol_score, 400.0)
            elif sym_suffix and (sym_suffix.lower() == id_suffix.lower() or sym_suffix.lower() == name_suffix.lower()):
                symbol_score = max(symbol_score, 300.0)
            # Tier 5: Substring / token containment
            elif len(sym_lower) >= 3 and (sym_lower in nid_lower or sym_lower in nname_lower):
                ratio = len(sym_lower) / max(len(nid), 1)
                symbol_score = max(symbol_score, 80.0 + ratio * 80.0)

        # Source-body BM25 on full Python AST node text
        bm25_score = 0.0
        counts = node_tokens_map[idx]
        dl = node_lens[idx]

        for qtok, token_idf in idf.items():
            if token_idf <= 0:
                continue
            tf = counts.get(qtok, 0)
            if tf > 0:
                tf_norm = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (dl / avg_dl)))
                bm25_score += token_idf * tf_norm * 25.0

        # Exact substring bonus in source text for distinctive multi-char query symbols
        raw_text = node.get("text") or ""
        phrase_bonus = 0.0
        for sym in query_symbols:
            if len(sym) >= 4 and sym in raw_text:
                phrase_bonus += 150.0

        total_base = symbol_score + bm25_score + phrase_bonus
        if total_base > 0:
            base_scores[nid] = total_base

    # 4. 1-hop Graph Centrality Bonus
    final_scores: Dict[str, float] = {}
    for nid, score in base_scores.items():
        centrality_bonus = 0.0
        neighbors = set(incoming_calls.get(nid, []) + outgoing_calls.get(nid, []))
        for neighbor in neighbors:
            if neighbor in base_scores:
                centrality_bonus += 0.15 * base_scores[neighbor]
        final_scores[nid] = score + min(centrality_bonus, 500.0)

    # 5. Sort nodes and prioritize source implementation nodes over tests
    scored_nodes = [(final_scores[str(n.get("id", ""))], n) for n in nodes if str(n.get("id", "")) in final_scores]
    scored_nodes.sort(key=lambda item: (item[0], -len(str(item[1].get("id", "")))), reverse=True)

    impl_results: List[Dict[str, Any]] = []
    test_results: List[Dict[str, Any]] = []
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

        # Check if node is a test node
        nfile = (node.get("file") or "").replace("\\", "/").strip().lstrip("/")
        is_test = (
            nid.startswith("tests.") or
            nid.startswith("test_") or
            ".tests." in nid or
            ".test_" in nid or
            nfile.startswith("tests/") or
            "/tests/" in nfile or
            "test_" in nfile
        )

        if is_test:
            test_results.append(node_entry)
        else:
            impl_results.append(node_entry)

    # Implementation nodes ranked first, followed by test nodes
    ordered_results = impl_results + test_results
    return ordered_results[:top_k]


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
