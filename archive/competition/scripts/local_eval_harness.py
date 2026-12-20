"""
Local Evaluation Harness for SWE-Gemma 4 AST Surgeon.

Evaluates AST localization performance against ground-truth patches across
competition benchmarks (FastAPI, Rich, Requests, HTTPX).
Integrates ast_navigator, stream_parser, and test_verifier to measure
candidate symbol resolution accuracy and per-task inference latency.
"""

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Set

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
from scripts.stream_parser import GemmaThoughtStreamParser
from scripts.test_verifier import compress_pytest_output, validate_clean_diff

# Reference v1 baseline metrics (41.09% / 53/129 hits)
V1_BASELINE: Dict[str, Any] = {
    "version": "v1_identifier_only",
    "total_tasks": 129,
    "evaluated_tasks": 129,
    "total_hits": 53,
    "hit_rate": 0.4109,
    "hit_rate_pct": "41.09%",
    "average_latency_ms": 72.33,
    "total_elapsed_seconds": 11.27,
    "top_k": 10,
    "by_repository": {
        "fastapi": {
            "evaluated": 67,
            "hits": 23,
            "hit_rate": 0.3433,
            "hit_rate_pct": "34.33%",
            "average_latency_ms": 112.55,
        },
        "httpx": {
            "evaluated": 1,
            "hits": 1,
            "hit_rate": 1.0,
            "hit_rate_pct": "100.00%",
            "average_latency_ms": 12.53,
        },
        "requests": {
            "evaluated": 13,
            "hits": 6,
            "hit_rate": 0.4615,
            "hit_rate_pct": "46.15%",
            "average_latency_ms": 9.5,
        },
        "rich": {
            "evaluated": 48,
            "hits": 23,
            "hit_rate": 0.4792,
            "hit_rate_pct": "47.92%",
            "average_latency_ms": 34.45,
        },
    },
}


def extract_patch_target_files(patch_text: str) -> List[str]:
    """
    Parses the reference patch text and returns the ordered list of modified
    source file paths (excluding /dev/null), normalized to POSIX slashes.
    """
    if not patch_text:
        return []

    files: List[str] = []
    seen: Set[str] = set()

    for line in patch_text.splitlines():
        line = line.strip()
        if line.startswith("+++ "):
            path = line[4:].strip()
            if path.startswith("b/"):
                path = path[2:]
            path = path.replace("\\", "/")
            if path and path != "/dev/null" and path not in seen:
                seen.add(path)
                files.append(path)
        elif line.startswith("--- "):
            path = line[4:].strip()
            if path.startswith("a/"):
                path = path[2:]
            path = path.replace("\\", "/")
            if path and path != "/dev/null" and path not in seen:
                seen.add(path)
                files.append(path)
        elif line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                b_path = parts[3]
                if b_path.startswith("b/"):
                    b_path = b_path[2:]
                elif b_path.startswith("a/"):
                    b_path = b_path[2:]
                b_path = b_path.replace("\\", "/")
                if b_path and b_path != "/dev/null" and b_path not in seen:
                    seen.add(b_path)
                    files.append(b_path)

    return files


def extract_patch_target_symbols(patch_text: str) -> List[str]:
    """
    Extracts function and class names from @@ ... @@ def/class hunk headers
    and modified (+/-) definition lines in a unified git patch.
    """
    if not patch_text:
        return []

    symbols: List[str] = []
    seen: Set[str] = set()

    def add_sym(s: str) -> None:
        cleaned = s.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            symbols.append(cleaned)

    for line in patch_text.splitlines():
        # Match @@ ... @@ hunk headers with def or class
        m_hunk = re.search(r"@@.*@@\s*(?:(?:async\s+)?def|class)\s+([a-zA-Z_]\w*)", line)
        if m_hunk:
            add_sym(m_hunk.group(1))

        # Match modified lines (+ or -) with def or class (excluding diff header lines)
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            m_def = re.search(r"^[+-]\s*(?:(?:async\s+)?def|class)\s+([a-zA-Z_]\w*)", line)
            if m_def:
                add_sym(m_def.group(1))

    return symbols


def evaluate_ast_localization_on_task(
    task: Dict[str, Any],
    graph_data: Dict[str, Any],
    top_k: int = 10,
) -> Dict[str, Any]:
    """
    Runs AST localization on a single task:
    1. Extracts candidate symbols from task["problem_statement"].
    2. Resolves nodes in graph_data matching candidate symbols.
    3. Checks whether resolved nodes match ground-truth files or modified symbols from task["patch"].
    4. Returns localization metrics and elapsed milliseconds.
    """
    t_start = time.perf_counter()

    problem_statement = task.get("problem_statement", "")
    candidate_symbols = extract_candidate_symbols(problem_statement)

    resolved_nodes = resolve_nodes_in_graph(graph_data, candidate_symbols, top_k=top_k)
    resolved_node_ids = [str(n.get("id", "")) for n in resolved_nodes if isinstance(n, dict)]

    patch_text = task.get("patch", "")
    ground_truth_files = extract_patch_target_files(patch_text)
    if not ground_truth_files and "target_files" in task:
        ground_truth_files = list(task["target_files"])

    ground_truth_symbols = extract_patch_target_symbols(patch_text)
    if not ground_truth_symbols and "target_symbols" in task:
        ground_truth_symbols = list(task["target_symbols"])

    hit = False

    # Check file matches
    gt_file_paths = [
        f[:-3] if f.endswith(".py") else f
        for f in ground_truth_files
    ]
    # Accommodate root directory package variations (src/, docs_src/, lib/)
    all_gt_fps = set(gt_file_paths)
    for fp in gt_file_paths:
        for pfx in ("src/", "docs_src/", "lib/", "tests/"):
            if fp.startswith(pfx):
                all_gt_fps.add(fp[len(pfx):])
    all_gt_mods = [fp.replace("/", ".") for fp in all_gt_fps]

    for node in resolved_nodes:
        if hit:
            break
        nid = str(node.get("id", ""))
        nfile = (node.get("file") or "").replace("\\", "/").strip().lstrip("/")
        nname = str(node.get("name", ""))

        # Direct file property match (including prefix variations)
        if nfile and any(
            nfile == gtf or gtf.endswith("/" + nfile) or nfile.endswith("/" + gtf) or
            any(gtf.startswith(pfx) and gtf[len(pfx):] == nfile for pfx in ("src/", "docs_src/", "lib/"))
            for gtf in ground_truth_files
        ):
            hit = True
            break

        # Module prefix and path matching
        for mod_prefix in all_gt_mods:
            if nid == mod_prefix or nid.startswith(mod_prefix + ".") or nid.startswith(mod_prefix + ":"):
                hit = True
                break
            # Dotted path to directory path match
            nid_as_path = nid.replace(".", "/").split(":")[0]
            for fp in all_gt_fps:
                if (
                    nid_as_path == fp or
                    nid_as_path.startswith(fp + "/") or
                    fp.endswith("/" + nid_as_path) or
                    nid_as_path.endswith("/" + fp)
                ):
                    hit = True
                    break
            if hit:
                break

        if hit:
            break

        # Target symbol matching
        nid_suffix = re.split(r"[.:]", nid)[-1]
        nname_suffix = re.split(r"[.:]", nname)[-1]
        for sym in ground_truth_symbols:
            if sym == "__init__":
                continue
            if sym in (nid_suffix, nname_suffix, nid, nname):
                hit = True
                break
            if f".{sym}" in nid or f":{sym}" in nid:
                hit = True
                break

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

    return {
        "instance_id": str(task.get("instance_id", "")),
        "repo": str(task.get("repo", "")),
        "candidate_symbols": candidate_symbols,
        "resolved_node_ids": resolved_node_ids,
        "ground_truth_files": ground_truth_files,
        "hit": hit,
        "elapsed_ms": elapsed_ms,
    }


def resolve_tasks_file(tasks_arg: Optional[str] = None) -> Path:
    """Resolves the tasks JSONL file path with fallback to fixtures."""
    if tasks_arg:
        p = Path(tasks_arg)
        if p.exists():
            return p

    default_data = REPO_ROOT / "data" / "tasks.jsonl"
    if default_data.exists():
        return default_data

    fixture_tasks = REPO_ROOT / "fixtures" / "tasks.jsonl"
    if fixture_tasks.exists():
        return fixture_tasks

    sample_tasks = REPO_ROOT / "fixtures" / "sample_tasks.jsonl"
    if sample_tasks.exists():
        return sample_tasks

    return default_data


def resolve_graphs_dir(graphs_arg: Optional[str] = None) -> Path:
    """Resolves the graphs directory with fallback to fixtures."""
    if graphs_arg:
        p = Path(graphs_arg)
        if p.exists():
            return p

    default_graphs = REPO_ROOT / "data" / "graphs"
    if default_graphs.exists():
        return default_graphs

    fallback_fixtures = REPO_ROOT / "fixtures"
    if fallback_fixtures.exists():
        return fallback_fixtures

    return default_graphs


def resolve_graph_path(task: Dict[str, Any], graphs_dir: Path) -> Optional[Path]:
    """Resolves the graph JSON file for a given task."""
    inst_id = str(task.get("instance_id", ""))
    repo = str(task.get("repo", ""))
    repo_short = repo.split("/")[-1] if "/" in repo else repo
    base_commit = str(task.get("base_commit", ""))

    # 1. <instance_id>.json
    if inst_id:
        p1 = graphs_dir / f"{inst_id}.json"
        if p1.exists():
            return p1

    # 2. <repo_short>_<base_commit>.json
    if repo_short and base_commit:
        p2 = graphs_dir / f"{repo_short}_{base_commit}.json"
        if p2.exists():
            return p2

    # 3. Base commit matching in filename
    if base_commit:
        matches = list(graphs_dir.glob(f"*{base_commit}*.json"))
        if matches:
            return matches[0]

    # 4. Fallback: sample_ast_graph.json
    sample_g = graphs_dir / "sample_ast_graph.json"
    if sample_g.exists():
        return sample_g

    return None


def run_benchmark(
    tasks_file: Path,
    graphs_dir: Path,
    limit: Optional[int] = None,
    top_k: int = 10,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Runs the full AST localization benchmark over the provided tasks.
    Saves both v1 baseline and v2 results for Paper Track ablation analysis.
    """
    if not tasks_file.exists():
        raise FileNotFoundError(f"Tasks file not found: {tasks_file}")
    if not graphs_dir.exists():
        raise FileNotFoundError(f"Graphs directory not found: {graphs_dir}")

    tasks: List[Dict[str, Any]] = []
    with open(tasks_file, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                try:
                    tasks.append(json.loads(line_str))
                except json.JSONDecodeError:
                    continue

    if limit is not None and limit > 0:
        tasks = tasks[:limit]

    total_tasks = len(tasks)
    task_results: List[Dict[str, Any]] = []
    by_repo: Dict[str, Dict[str, Any]] = {}

    bench_start = time.perf_counter()

    for idx, task in enumerate(tasks, 1):
        repo_raw = str(task.get("repo", "unknown"))
        repo_short = repo_raw.split("/")[-1] if "/" in repo_raw else repo_raw

        graph_path = resolve_graph_path(task, graphs_dir)
        if not graph_path or not graph_path.exists():
            result = {
                "instance_id": str(task.get("instance_id", "")),
                "repo": repo_raw,
                "candidate_symbols": [],
                "resolved_node_ids": [],
                "ground_truth_files": extract_patch_target_files(task.get("patch", "")),
                "hit": False,
                "elapsed_ms": 0.0,
                "error": f"Graph file not found for task {task.get('instance_id')}",
            }
        else:
            with open(graph_path, "r", encoding="utf-8") as gf:
                graph_data = json.load(gf)
            result = evaluate_ast_localization_on_task(task, graph_data, top_k=top_k)

        task_results.append(result)

        if repo_short not in by_repo:
            by_repo[repo_short] = {"evaluated": 0, "hits": 0, "latencies_ms": []}
        by_repo[repo_short]["evaluated"] += 1
        if result.get("hit"):
            by_repo[repo_short]["hits"] += 1
        by_repo[repo_short]["latencies_ms"].append(result.get("elapsed_ms", 0.0))

    total_elapsed = time.perf_counter() - bench_start
    total_hits = sum(1 for r in task_results if r.get("hit"))
    hit_rate = round(total_hits / max(total_tasks, 1), 4)
    all_latencies = [r.get("elapsed_ms", 0.0) for r in task_results]
    avg_latency = round(sum(all_latencies) / max(len(all_latencies), 1), 2)

    by_repo_summary: Dict[str, Dict[str, Any]] = {}
    for rname, rdata in sorted(by_repo.items()):
        cnt = rdata["evaluated"]
        hts = rdata["hits"]
        lats = rdata["latencies_ms"]
        by_repo_summary[rname] = {
            "evaluated": cnt,
            "hits": hts,
            "hit_rate": round(hts / max(cnt, 1), 4),
            "hit_rate_pct": f"{hts / max(cnt, 1) * 100:.2f}%",
            "average_latency_ms": round(sum(lats) / max(len(lats), 1), 2),
        }

    v2_summary = {
        "total_tasks": total_tasks,
        "evaluated_tasks": len(task_results),
        "total_hits": total_hits,
        "hit_rate": hit_rate,
        "hit_rate_pct": f"{hit_rate * 100:.2f}%",
        "average_latency_ms": avg_latency,
        "total_elapsed_seconds": round(total_elapsed, 2),
        "top_k": top_k,
    }

    hits_diff = total_hits - V1_BASELINE["total_hits"]
    rate_diff = round((hit_rate - V1_BASELINE["hit_rate"]) * 100.0, 2)
    rel_diff = round(((hit_rate - V1_BASELINE["hit_rate"]) / V1_BASELINE["hit_rate"]) * 100.0, 2)

    ablation_comparison = {
        "v1_baseline": V1_BASELINE,
        "v2_hybrid_ast": {
            **v2_summary,
            "by_repository": by_repo_summary,
        },
        "improvement": {
            "hits_gain": f"+{hits_diff} hits" if hits_diff >= 0 else f"{hits_diff} hits",
            "hit_rate_gain": f"+{rate_diff:.2f}%" if rate_diff >= 0 else f"{rate_diff:.2f}%",
            "relative_gain_pct": f"+{rel_diff:.2f}%" if rel_diff >= 0 else f"{rel_diff:.2f}%",
        },
    }

    report = {
        "ablation_comparison": ablation_comparison,
        "summary": v2_summary,
        "by_repository": by_repo_summary,
        "task_results": task_results,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as out_f:
            json.dump(report, out_f, indent=2)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local evaluation harness for SWE-Gemma AST localization on competition datasets."
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default=None,
        help="Path to tasks.jsonl dataset file (default: data/tasks.jsonl).",
    )
    parser.add_argument(
        "--graphs-dir",
        type=str,
        default=None,
        help="Path to directory containing codebase AST graph JSON files (default: data/graphs).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=129,
        help="Maximum number of tasks to evaluate (default: 129).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Top-K AST candidate nodes to resolve per task (default: 10).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/ast_localization_benchmark.json",
        help="Path to save benchmark JSON report (default: results/ast_localization_benchmark.json).",
    )

    args = parser.parse_args()

    tasks_file = resolve_tasks_file(args.tasks)
    graphs_dir = resolve_graphs_dir(args.graphs_dir)
    output_path = Path(args.output) if args.output else None

    print(f"=== SWE-Gemma 4 AST Localization Evaluation Harness ===")
    print(f"Tasks file:  {tasks_file}")
    print(f"Graphs dir:  {graphs_dir}")
    print(f"Task limit:  {args.limit}")
    print(f"Top-K nodes: {args.top_k}")
    print("=" * 55)

    report = run_benchmark(
        tasks_file=tasks_file,
        graphs_dir=graphs_dir,
        limit=args.limit,
        top_k=args.top_k,
        output_path=output_path,
    )

    summary = report["summary"]
    ablation = report["ablation_comparison"]
    v1 = ablation["v1_baseline"]
    imp = ablation["improvement"]

    print(f"\nEvaluation Complete (v2 Hybrid AST Scorer):")
    print(f"  Evaluated Tasks:  {summary['evaluated_tasks']}/{summary['total_tasks']}")
    print(f"  Overall Hits:     {summary['total_hits']}")
    print(f"  Overall Hit Rate: {summary['hit_rate_pct']}")
    print(f"  Average Latency:  {summary['average_latency_ms']} ms/task")
    print(f"  Total Duration:   {summary['total_elapsed_seconds']} s")

    print(f"\nAblation Comparison (Paper Track):")
    print(f"  v1 Baseline:  {v1['total_hits']}/{v1['total_tasks']} ({v1['hit_rate_pct']})")
    print(f"  v2 Hybrid:    {summary['total_hits']}/{summary['total_tasks']} ({summary['hit_rate_pct']})")
    print(f"  Absolute:     {imp['hit_rate_gain']} ({imp['hits_gain']})")
    print(f"  Relative:     {imp['relative_gain_pct']}")

    print(f"\nPer-Repository Breakdown (v2):")
    for repo_name, stats in report["by_repository"].items():
        v1_repo = v1["by_repository"].get(repo_name, {})
        v1_str = f"v1: {v1_repo.get('hit_rate_pct', 'N/A'):>7s}" if v1_repo else ""
        print(
            f"  {repo_name:12s} | "
            f"Hits: {stats['hits']:2d}/{stats['evaluated']:2d} ({stats['hit_rate_pct']:>7s}) | "
            f"{v1_str} | "
            f"Avg Latency: {stats['average_latency_ms']:6.1f} ms"
        )

    if output_path:
        print(f"\nReport successfully saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
