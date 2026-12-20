# Gemma 4 Developer Agent Skill (`gemma4-dev`)

[![ClawHub](https://img.shields.io/badge/ClawHub-gemma4--dev%20v2.0.1-blue)](https://clawhub.ai/johngreenfield/skills/gemma4-dev)

**`gemma4-dev` v2.0.1** is a lightweight, zero-dependency OpenClaw skill and CLI toolkit distilled from the Kaggle **Gemma 4 Developer Agent** competition (`v1.0`–`v1.22`). It equips local and hosted Gemma 4 coding agents (Ollama, `llama-server`, vLLM) with a proven **Locate → Anchor → Patch → Verify** workflow and fail-closed `<thought>` stream parsing.

## Installation via ClawHub

```bash
clawhub install gemma4-dev
```

## Local OpenClaw Usage

Once installed, OpenClaw automatically loads `SKILL.md` and exposes the zero-dependency Python CLI helpers in `scripts/` (zero network calls, zero environment-variable reads):

| Script | Purpose |
| :--- | :--- |
| `scripts/ast_navigator.py` | Hybrid Ripgrep (`rg`, optional with stdlib fallback) + Python `ast` symbol outlining and BM25/IDF workspace localization |
| `scripts/state_anchor.py` | Session- and workspace-scoped compaction state anchor in the OS temp directory (`init` + explicit `--session <id>`) |
| `scripts/safe_patcher.py` | 1-strike backtick-safe exact patcher (`--stdin` JSON heredoc, `[[BACKTICK]]` → `chr(96)` expansion, optional `--workspace` containment, pre-write `ast.parse()` syntax check) |
| `scripts/test_verifier.py` | Dual-stage test verifier (`shell=False`, allowlisted test runners), auto-detecting `pytest`, `unittest`, `phpunit`/`composer`, `npm`, `cargo`, `go`, plus traceback compression and diff guardrails |
| `scripts/stream_parser.py` | Fail-closed `<thought>...</thought>` streaming parser for Gemma 4 applications |

### Quick CLI Examples

```bash
# 1. Locate candidate symbols in a live repository
python3 scripts/ast_navigator.py --workspace . --problem "ValidationError in parse_header"

# 2. Initialize a session ID and save a compaction-immune breadcrumb outside git
python3 scripts/state_anchor.py init
python3 scripts/state_anchor.py --session "<id>" write "TARGET: src/parser.py:42 | FIX: reject CR/LF"

# 3. Apply a backtick-safe patch in one turn via stdin JSON heredoc
python3 scripts/safe_patcher.py --workspace . --stdin --check-syntax <<'EOF'
{"file": "src/parser.py", "old": "return val", "new": "return val.strip()"}
EOF

# 4. Run dual-stage verification (targeted first, broader suite second)
python3 scripts/test_verifier.py --workspace . --target tests/test_parser.py -k "test_header"
```

## References & Archive

- [`references/competition-tuning.md`](references/competition-tuning.md) — Competition ablation findings (`v1.0`–`v1.22`) and Ollama / `llama-server` / vLLM tuning notes.
- [`references/hardware-sizing.md`](references/hardware-sizing.md) — Gemma 4 model portfolio, VRAM footprints, and KV cache sizing.
- [`examples/`](examples/) — Standalone v1 deployment references kept in GitHub and excluded from the ClawHub skill bundle.
- [`archive/competition/`](archive/competition/) — Archived Kaggle ADK submission configs, packager, SWE-bench local eval harness, and Technical Paper draft (excluded from the ClawHub skill bundle).

## Running Tests

```bash
pytest
```

## Competition Background

Built from empirical telemetry across 13 Kaggle **Gemma 4 Developer Agent** submissions (`google/gemma-4-31b-it-qat-w4a16-ct`), preserving all five competition-validated mechanisms—single-agent focus, hybrid Ripgrep/AST localization, 1-strike backtick-safe patching, compaction-immune state anchoring, and dual-stage verification—while stripping Kaggle/SWE-bench container scaffolding out of the publishable ClawHub bundle.
