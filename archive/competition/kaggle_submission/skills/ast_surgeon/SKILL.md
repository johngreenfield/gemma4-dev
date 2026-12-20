---
name: ast_surgeon
description: "Deterministic AST multigraph and scoped pytest verification tools"
---

# AST Surgeon Skill

This skill equips Gemma 4 Developer Agent with deterministic tools to inspect codebase Abstract Syntax Tree (AST) multigraphs, localize bugs, and execute scoped test suites.

## Bundled Helper Scripts (`scripts/`)

Helper scripts are located in `scripts/` relative to this skill directory:

1. **`stream_parser.py`**:
   - Parses streaming token chunks from Gemma 4 models in real time.
   - Isolates `<thought>...</thought>` reasoning blocks from external tool calls and final responses.
   - Enforces fail-closed token stream termination to guarantee thought trace isolation.

2. **`ast_navigator.py`**:
   - Extracts candidate symbols (identifiers, dotted paths, file paths) from bug descriptions.
   - Resolves top candidate symbols against AST multigraphs using 4-tier matching.
   - Extracts 1-hop caller/callee relationships from graph edges and formats compact (<120 line) surgical briefings.

3. **AST Multigraph Queries**:
   - Query code structural relationships (calls, imports, inheritance) without loading entire source files into context.
   - Access nodes and edges to inspect symbol neighbors (`get_code_neighbors`).

## Invocation Patterns

Agents invoke bundled helper scripts via `run_skill_script`:

```bash
# Example: Stream parsing verification
python scripts/stream_parser.py

# Example: Run scoped verification
pytest tests/ -k "test_targeted_feature"
```

## Workflow Guidelines

- **Locate**: Identify the affected symbol's AST node (`id`, `file`, `line`).
- **Traverse**: Examine incoming and outgoing edges (`calls`, `imports`, `inherits`) to uncover root causes.
- **Verify**: Run focused pytest invocations against the minimal reproducing slice.
