---
name: gemma4-dev
version: 2.0.0
description: "Gemma 4 coding toolkit (Locate -> Anchor -> Patch -> Verify): Ripgrep/AST search, session anchors, backtick-safe patching, dual-stage test verifier."
metadata:
  openclaw:
    homepage: https://github.com/johngreenfield/gemma4-dev
    requires:
      bins:
        - git
      anyBins:
        - python3
        - python
    envVars:
      - name: GEMMA4_DEV_SESSION_ID
        required: false
        description: "Optional session identifier used by state_anchor.py to isolate concurrent OpenClaw session anchor files."
---

# Gemma 4 Developer Agent Skill (`gemma4-dev`)

A lean, single-agent software engineering workflow engineered for local and hosted **Gemma 4** models (Ollama, `llama-server`, vLLM).

> **Tip:** Installing `rg` (ripgrep) is recommended for fastest workspace search; `{baseDir}/scripts/ast_navigator.py` automatically falls back to stdlib `os.walk` + `re` when `rg` is absent. On Windows where `python3` is not aliased, invoke `python` instead.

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
Before editing—and after each key finding—persist a compact 1–3 line breadcrumb outside the repository using `{baseDir}/scripts/state_anchor.py`. Files are stored in the OS temp directory hashed by canonical workspace path and `GEMMA4_DEV_SESSION_ID`, so concurrent sessions never collide and `git status` stays clean. **Re-read the anchor immediately after context compaction** to restore target files and edit progress without re-searching, and clear it once the task is finished.

```bash
python3 "{baseDir}/scripts/state_anchor.py" write "TARGET: pkg/module.py:42-68 | FIX: validate newline in header"
python3 "{baseDir}/scripts/state_anchor.py" read
python3 "{baseDir}/scripts/state_anchor.py" clear
```

### 3. Patch (1-Strike Backtick-Safe Fallback)
- Keep `edit_file` blocks compact (3–15 lines) and avoid editing unrelated docstrings.
- Backtick characters (`` ` ``) inside structured edit tool arguments frequently trigger parser failures on quantized Gemma 4 backends (vLLM, Ollama, `llama-server`).
- **1-Strike Rule:** If an edit tool fails once—or if the target block contains backticks—do **not** retry the same edit call. Apply the patch in one shell turn via `{baseDir}/scripts/safe_patcher.py` with `--stdin` (optionally replacing `[[BACKTICK]]` with `chr(96)` and checking Python syntax before writing):

```bash
python3 "{baseDir}/scripts/safe_patcher.py" --stdin --check-syntax <<'EOF'
{
  "file": "path/to/module.py",
  "old": "exact existing lines",
  "new": "exact replacement lines",
  "backtick_token": "[[BACKTICK]]"
}
EOF
```

### 4. Verify (Dual-Stage Test Runner & Diff Guardrail)
Run verification in two stages: **Stage 1** reproduces the targeted failure fast; **Stage 2** runs the broader regression suite only after Stage 1 passes.

```bash
# Auto-detects pytest, unittest, phpunit/composer, npm, cargo, go
python3 "{baseDir}/scripts/test_verifier.py" --workspace . --target tests/test_module.py -k "test_case"

# Stage 1 only (fast iteration) or explicit command override
python3 "{baseDir}/scripts/test_verifier.py" --workspace . --stage1-only --target tests/test_module.py -k "test_case"
python3 "{baseDir}/scripts/test_verifier.py" --workspace . --cmd "pytest tests/test_module.py -k test_case -q"

# Validate diff cleanliness before finalizing
git diff | python3 "{baseDir}/scripts/test_verifier.py" --diff -
```

If an isolated environment lacks optional test-only packages (`ModuleNotFoundError`), pass `--ignore-missing-wheels` rather than reverting a verified fix.

## Thinking Stream Isolation
When building apps that stream Gemma 4 `<thought>...</thought>` output, isolate reasoning fail-closed using `{baseDir}/scripts/stream_parser.py` (`GemmaThoughtStreamParser`) so unclosed or split tags never leak into user-facing text.

## References (Load On Demand)
- `{baseDir}/references/competition-tuning.md` — Deep rationale for the 5 competition mechanisms, Kaggle ablation findings, and Ollama / `llama-server` / vLLM sampling tips.
- `{baseDir}/references/hardware-sizing.md` — Gemma 4 model tiers (31B QAT, 31B, 26B A4B MoE, 12B, E4B, E2B), VRAM, and KV cache sizing.
- `{baseDir}/references/multimodal.md` — Native audio and vision turn formatting for multimodal Gemma 4 models.
