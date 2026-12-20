---
name: gemma4-dev
version: 2.0.1
description: "Gemma 4 coding toolkit: ripgrep/AST search, isolated session anchors, safe patching, dual-stage test verification, and <thought> stream parsing."
metadata:
  openclaw:
    homepage: https://github.com/johngreenfield/gemma4-dev
    requires:
      bins:
        - git
      anyBins:
        - python3
        - python
---

# Gemma 4 Developer Agent Skill (`gemma4-dev`)

A lean, single-agent software engineering workflow engineered for local and hosted **Gemma 4** models (Ollama, `llama-server`, vLLM).

> **Tip:** Installing `rg` (ripgrep) is recommended for fastest workspace search; `{baseDir}/scripts/ast_navigator.py` automatically falls back to stdlib `os.walk` + `re` when `rg` is absent. On Windows where `python3` is not aliased, invoke `python` instead.

## Scope & Boundaries
- **Workspace-scoped file reads/edits**: Localization and patching operate on local workspace files (use `--workspace .` on `safe_patcher.py` to enforce directory containment).
- **OS-temp session anchors**: Breadcrumbs live exclusively in `tempfile.gettempdir()/gemma4-dev-anchors/` keyed by canonical workspace path and an explicit `--session <id>`.
- **Local `shell=False` test execution**: `test_verifier.py` runs allowlisted test runners directly with `shell=False` and rejects shell control operators.
- **Zero network or environment-variable access**: All bundled scripts use only the Python standard library, make zero network calls, and read zero environment variables.

## Core Loop: Locate → Anchor → Patch → Verify

Keep exploration focused, apply your first surgical edit early (aim for within ~8–12 tool calls on typical defects), and iterate cleanly on test feedback rather than stalling in open-ended search loops.

### 1. Locate (Hybrid Ripgrep + AST)
Batch symbol discovery instead of querying one symbol per turn. Prioritize implementation modules over test files and check parallel sync/async or sibling packages.

```bash
# Hybrid workspace search + on-the-fly AST BM25 ranking
python3 "{baseDir}/scripts/ast_navigator.py" --workspace . --problem "<issue summary>" --top-k 5

# Fast regex/literal search (uses rg if installed, else Python fallback)
python3 "{baseDir}/scripts/ast_navigator.py" --workspace . --query "sym1|sym2"

# Structural class/function outline without reading an entire file
python3 "{baseDir}/scripts/ast_navigator.py" --outline path/to/module.py
```

### 2. Anchor (Compaction-Immune Session State)
Initialize a random session ID once per task (`init`), then pass `--session <id>` explicitly on every `write`, `read`, `append`, `clear`, or `path` call so concurrent sessions never collide and `git status` stays clean. **Re-read the anchor immediately after context compaction** to restore target files and edit progress without re-searching, and clear it once the task is finished.

```bash
# Generate a fresh cryptographically random session ID
python3 "{baseDir}/scripts/state_anchor.py" init

# Persist, re-read after compaction, and clean up using explicit --session <id>
python3 "{baseDir}/scripts/state_anchor.py" --session "<id>" write "TARGET: pkg/module.py:42-68 | FIX: validate newline in header"
python3 "{baseDir}/scripts/state_anchor.py" --session "<id>" read
python3 "{baseDir}/scripts/state_anchor.py" --session "<id>" clear
```

### 3. Patch (1-Strike Backtick-Safe Fallback)
- Keep `edit_file` blocks compact (3–15 lines) and avoid editing unrelated docstrings.
- Backtick characters (`` ` ``) inside structured edit tool arguments frequently trigger parser failures on quantized Gemma 4 backends (vLLM, Ollama, `llama-server`).
- **1-Strike Rule:** If an edit tool fails once—or if the target block contains backticks—do **not** retry the same edit call. Apply the patch in one shell turn via `{baseDir}/scripts/safe_patcher.py` with `--stdin` (optionally replacing `[[BACKTICK]]` with `chr(96)` and validating Python syntax via `ast.parse()` before writing):

```bash
python3 "{baseDir}/scripts/safe_patcher.py" --workspace . --stdin --check-syntax <<'EOF'
{
  "file": "path/to/module.py",
  "old": "exact existing lines",
  "new": "exact replacement lines",
  "backtick_token": "[[BACKTICK]]"
}
EOF
```

### 4. Verify (Dual-Stage Test Runner & Diff Guardrail)
Run verification in two stages: **Stage 1** reproduces the targeted failure fast; **Stage 2** runs the broader regression suite only after Stage 1 passes. Commands execute with `shell=False` and validate custom `--cmd` overrides against an explicit test-runner allowlist.

```bash
# Auto-detects pytest, unittest, phpunit/composer, npm, cargo, go
python3 "{baseDir}/scripts/test_verifier.py" --workspace . --target tests/test_module.py -k "test_case"

# Stage 1 only (fast iteration) or explicit allowlisted command override
python3 "{baseDir}/scripts/test_verifier.py" --workspace . --stage1-only --target tests/test_module.py -k "test_case"
python3 "{baseDir}/scripts/test_verifier.py" --workspace . --cmd "pytest tests/test_module.py -k test_case -q"

# Validate diff cleanliness before finalizing
git diff | python3 "{baseDir}/scripts/test_verifier.py" --diff -
```

If an isolated environment lacks optional test-only packages (`ModuleNotFoundError` / `ImportError`), the verifier keeps `passed=False` and flags `dependency_error: true` in the JSON report so you can distinguish environment gaps from code regressions.

## Thinking Stream Isolation
When building apps that stream Gemma 4 `<thought>...</thought>` output, isolate reasoning fail-closed using `{baseDir}/scripts/stream_parser.py` (`GemmaThoughtStreamParser`) so unclosed or split tags never leak into user-facing text.

## References (Load On Demand)
- `{baseDir}/references/competition-tuning.md` — Deep rationale for the 5 competition mechanisms, Kaggle ablation findings, and Ollama / `llama-server` / vLLM sampling tips.
- `{baseDir}/references/hardware-sizing.md` — Gemma 4 model tiers (31B QAT, 31B, 26B A4B MoE, 12B, E4B, E2B), VRAM, and KV cache sizing.
