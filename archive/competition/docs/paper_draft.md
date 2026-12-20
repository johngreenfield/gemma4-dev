# SWE-Gemma AST Surgeon: Deterministic Localization, Parser-Resilient Editing, and Compaction-Immune Single-Agent Engineering on Quantized Gemma 4

**Author:** John Greenfield  
**Competition Tracks:** Featured Leaderboard Track & Technical Paper Track  
**Primary Evaluated Checkpoint:** `google/gemma-4-31b-it-qat-w4a16-ct` (4x NVIDIA L4 24GB GPUs, vLLM `max_model_len=32768`)  
**Repository & Open-Source Toolkit:** `gemma4-dev` (`v2-competition` / `v1.0` - `v1.22`)

---

## Abstract

Autonomous software engineering (SWE) agents operating on real-world repositories face strict wall-clock timeouts, tight tool-call quotas, hermetic sandbox asymmetries, and lossy context compaction. While multi-agent delegation hierarchies and exhaustive test-file regression gates are widely assumed to improve issue resolution, our empirical telemetry across 13 leaderboard iterations (`v1.0` through `v1.22`) on the Kaggle **Gemma 4 Developer Agent** benchmark reveals the opposite under fixed hardware envelopes (4x NVIDIA L4 GPUs serving `gemma-4-31b-it-qat-w4a16-ct`). Multi-agent orchestration, visible reasoning prefixes, and broad pre-submit test gates induce continuation-nudge resets, context compaction amnesia, and false-negative patch reverts, whereas a strictly bounded single-agent loop with parser-resilient editing and one-shot verification achieves rapid, reliable patch synthesis.

In this paper, we present **SWE-Gemma AST Surgeon**, an open-source, zero-dependency engineering harness and declarative Google ADK agent architecture. We make five concrete contributions:
1. **End-to-End Leaderboard Ablation Trajectory (`v1.0` to `v1.22`)**: We document a controlled progression across submissions `v1.0` through `v1.22`, isolating how stripping sub-agent handoff latency, enforcing an early edit deadline (Call 10-12), maintaining a **4,096-token thinking budget**, and eliminating Google ADK `{...}` session-state template collisions lifted performance from `0.00` to our **`0.20` baseline** (`v1.5`), within 2 resolved tasks of 1st place (`0.24`).
2. **Forensic Isolation of Container Asymmetry, Parser Corruption & Compaction Amnesia (`v1.6`-`v1.9` vs. `v1.20`)**: By comparing byte-identical YAML configurations between `v1.5` (`0.20`) and `v1.9` (`0.13`), we prove that mandatory full-file `pytest` regression checks trigger pre-existing `ModuleNotFoundError` collection failures in the agent sandbox (where test wheels such as `dirty_equals`, `inline_snapshot`, and `pytest_httpbin` are absent in Container A but present in Container B), causing the agent to revert valid fixes and cross ADK's 15-turn / 14,336-token compaction cliff. We further address the **25.6% vLLM `gemma4` backtick tool-parser failure rate** via a backtick-free `edit_file` protocol with a 1-strike inline Python (`EOF`) fallback and `/tmp/anchor.txt` compaction state persistence in `v1.20`.
3. **Hybrid Symbol + Source-Body BM25 AST Localization (`41.09%` to `67.44%`)**: Across all 129 public benchmark tasks (`fastapi`, `rich`, `requests`, `httpx`), we show that extending static NetworkX AST graph resolution with Inverse Document Frequency (IDF) scoring over function body source text (`nodes[*].text`), 1-hop `calls` graph centrality, and implementation-over-test prioritization increases Top-10 zero-LLM localization hit rates from **41.09% (53/129)** to **67.44% (87/129)**—and **92.31% (12/13)** on `psf/requests`—at **222.39 ms/task** on a consumer CPU.
4. **The Prompt Over-Specification Penalty (-40% Ablation in `v1.6`)**: We demonstrate that expanding system instructions by +47% (`4,048` -> `5,960` bytes) with hardcoded repository file paths induced severe filename anchoring bias and delayed patch submission, establishing that concise, dynamic-feedback instruction templates outperform static architectural maps.
5. **Fail-Closed Thought Streaming & Reproducible Build Validation**: We detail our standalone standard-library modules (`stream_parser.py`, `ast_navigator.py`, `test_verifier.py`, `build_kaggle_submission.py`) that enforce zero `<|thought|>` tag leakage, compress verbose `pytest` tracebacks by >80%, and programmatically verify cross-file schema, tool, and zero-brace (`{}`) invariants across 38 automated unit tests.

---

## 1. Introduction & Operational Constraints

Evaluating open-weights language models on interactive software engineering benchmarks such as `swegemma` requires reconciling reasoning depth with strict container, parser, and context-management constraints. In the competition environment, every task executes across a two-container lifecycle:
- **Host Inference Engine**: 4x NVIDIA L4 GPUs (`96 GB` total VRAM) running vLLM (`tensor_parallel_size=4`, `max_model_len=32768`, `tool_call_parser="gemma4"`, `reasoning_parser="gemma4"`).
- **Google ADK Event Compaction**: The harness configures `EventsCompactionConfig(token_threshold=14336, compaction_interval=15, event_retention_size=5)`, compacting prior conversation history down to the most recent 5 events whenever total tokens exceed `14,336` or turn count reaches multiples of `15`.
- **Container A (Agent Sandbox)**: An air-gapped Docker container (`network_mode="none"`, `4 GiB` RAM, `2 vCPUs`) mounting the target repository snapshot at `/workspace` with forward Git history stripped. Crucially, even if the agent exhausts its time or tool-call budget without invoking `submit_patch`, the harness automatically extracts `git add -N . && git diff --binary HEAD` when the working tree is modified. However, Container A omits several optional test-only wheels (`dirty_equals`, `inline_snapshot`, `annotated_doc`, `typing_inspection`, `pytest_httpbin`), causing unselective `pytest` collection to fail on 57 of 67 public `fastapi` tasks.
- **Container B (Verification Sandbox)**: Runs only when `agent_patch` is non-empty. Strips any agent modifications to protected test or runner configuration files (`test_*.py`, `*_test.py`, `tests/`, `conftest.py`, `pytest.ini`, `pyproject.toml`), applies the hidden `test_patch`, and grades resolution via hermetic `pytest` in a fully provisioned test environment.

Our experiments demonstrate that agent failures under these constraints rarely stem from reasoning deficits in `gemma-4-31b-it-qat-w4a16-ct`, but rather from **systems-level friction**: vLLM backtick delimiter corruption during `edit_file` calls, false-negative test collection errors in Container A, ADK continuation-nudge loops, and context amnesia following Turn-15 compaction.

---

## 2. System Architecture (`v1.22`)

```mermaid
graph TD
    A["Issue Description & Problem Statement"] --> B["Gemma 4 AST Surgeon (v1.22)<br/>(gemma-4-31b-it-qat-w4a16-ct | Zero Pre-Tool Text)"]
    B --> C["Calls 1-8: Batched Ripgrep & Multi-Symbol Search<br/>rg -n sym1|sym2 + rg -l tests + read_file"]
    C --> D{"Call 12 Hard Edit Deadline"}
    D -->|"No Backticks in Target"| E["Compact edit_file (5-15 lines)"]
    D -->|"Contains Backticks or 1st Failure"| F["1-Strike Inline Python Patch<br/>(run_command EOF + chr(96))"]
    E --> G["Calls 12-34: Post-Edit Refinement Across Siblings<br/>pytest -k on existing tests + multi-file sync"]
    F --> G
    G --> H["Clean Working Tree Check & Immediate submit_patch()<br/>(Graded Hermetically in Container B)"]
```

### 2.1 Model, Quantization & Context Window Calibration
- **Base Checkpoint**: `google/gemma-4-31b-it-qat-w4a16-ct` (31B dense transformer, Quantization-Aware Trained at W4A16 precision, occupying ~17.5 GB VRAM across 4x L4 GPUs).
- **Sampling & Reasoning Calibration (`configs/sampling.yaml`)**:
  - **Thinking Budget (`4,096` tokens, `include_thoughts: true`)**: Maintaining a 4,096-token internal reasoning budget is essential for multi-file root-cause localization; halving `thinking_budget` to `2048` in `v1.3` truncated reasoning mid-thought and reduced resolution rate by 33% (`0.15` -> `0.10`), while native thought retention eliminates the need for visible reasoning prefixes.
  - **Full Output Token Allocation (`max_output_tokens: 16384`)**: Restores full headroom for multi-file code replacements and verbose tracebacks.
  - **Temperature Calibration (`1.0`)**: Provides essential hypothesis exploration during `<|thought|>` generation and multi-candidate localizations across sibling packages.
- **Per-Task Operational Envelope (`eval_config.yaml`)**:
  - `v1.22` Calibrated Envelope: `max_tool_calls: 36`, `max_time_minutes: 7`, `max_turns: 42`, `timeout_seconds: 240`. Preserves the proven 7-minute wall-clock ceiling (avoiding the 8-minute global evaluation timeout cliff seen in `v1.2` and `v1.7`) while expanding tool-call headroom to 36 calls so multi-file repairs are never prematurely terminated.

### 2.2 Streamlined Single-Agent Tool Binding & Graph Tool Policy
To prevent multi-agent handoff latency (`SequentialAgent` continuation-nudge resets and shared-session event duplication), the root `LlmAgent` is bound to seven tools in `agent.yaml`:
1. `run_command`: Sandboxed `/bin/bash` execution in `/workspace` (5,000-character stdout/stderr cap; 180s command timeout in `v1.20`).
2. `read_file`: Windowed file inspection (capped at 150 lines / 10,000 characters per call).
3. `edit_file`: 3-tier string replacement (`exact` -> `flexible` whitespace -> `regex` token matching), governed in `v1.20` by a strict backtick ban and 1-strike fallback.
4. `write_file`: File creation utility (restricted to `/tmp/` scratch scripts).
5. `get_status`: Zero-cost budget and patch telemetry (`count_tool_call=False`).
6. `submit_patch`: Zero-cost patch extraction and loop termination trigger (`count_tool_call=False`).
7. `get_code_neighbors`: Retained in `agent.yaml` to satisfy cross-file schema validation (`validate_cross_file_consistency`) while explicitly forbidden at runtime in `prompts/system.md` so the agent relies on zero-latency `rg` and inline AST inspection rather than uncalibrated graph queries.

---

## 3. Empirical Leaderboard Progression & Root-Cause Ablations

The official Kaggle leaderboard evaluates submissions using truncated two-decimal resolution scoring. Table 1 summarizes our complete submission telemetry across `v1.0` through `v1.22` evaluated against the 129-task public benchmark.

### Table 1: Official Kaggle Leaderboard Ablation Trajectory (`v1.0` - `v1.22`)

| Version | Architecture & Toolset | Budget (`Time / Calls / Turns`) | `Temp / Think / MaxOut` | Key Modification & Diagnostic Finding | Official Kaggle Score |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **v1.0** | Initial scaffold (pre-schema alignment) | Default | `1.0 / 4096 / 16384` | Missing `!include` directives and explicit `tools:` registry list; agent executed with 0 workspace tools. | **`0.00`** |
| **v1.1** | Multi-agent (`code_analyzer` sub-agent + `skills/ast_surgeon`) | `5m / 35c / 45t` (`120s` timeout) | `1.0 / 4096 / 16384` | Host-vs-container `skills:` split and sub-agent handoff burned the 5-minute clock before `edit_file`. | **`0.00`** |
| **v1.2** | **Streamlined Single-Agent** (6 core tools + `get_code_neighbors`) | `8m / 28c / 40t` (`240s` timeout) | `1.0 / 4096 / 16384` | Stripped sub-agents/skills; introduced **Call-12 Edit Deadline** and `temperature: 1.0`. First breakthrough (~13h run). | **`0.15`** |
| **v1.3** | Single-Agent + all 9 tools (`search_similar_code`, `get_code_subgraph`) | `6m / 24c / 32t` (`240s` timeout) | `1.0 / 2048 / 16384` | **Negative Ablation (-33%):** Halving `thinking_budget` to `2048` truncated reasoning mid-thought; Call-9 deadline forced premature edits. | **`0.10`** |
| **v1.4** | Restored `v1.2` core + compact `pytest` + refinement loop | `8m / 28c / 40t` (`240s` timeout) | `1.0 / 4096 / 16384` | Unescaped `{...}` f-string in `prompts/system.md` collided with Google ADK `session.state` interpolation on startup. | **`Exception`** |
| **v1.5** | Hardened Single-Agent (**0 `{}` braces**) + Hybrid `rg`/AST locator | `7m / 26c / 38t` (`240s` timeout) | `1.0 / 4096 / 16384` | **Primary Gold Standard:** Zero `{}` braces, `--glob "!tests/*"` filtering, compact `pytest -k`, immediate `submit_patch` on pass. | **`0.20`** |
| **v1.6** | `v1.5` core + Repo Architectural Maps + `py_compile` gate | `7m / 26c / 38t` (`240s` timeout) | `1.0 / 4096 / 16384` | **Negative Ablation (-40%):** Prompt bloat (`4,048` -> `5,960` bytes) induced filename anchoring bias; pre-submit gate delayed submission. | **`0.12`** |
| **v1.7** | Reverted `v1.5` prompt + Low Temperature (`0.4`) + `8m` Budget | `8m / 28c / 40t` (`240s` timeout) | `0.4 / 4096 / 16384` | Exact `4,048`-byte `v1.5` prompt with `temperature: 0.4` and `8m` budget; hit `edit_file` retry loops without a Python fallback. | **`0.15`** |
| **v1.8** | 6-Tool Core + Visible `[JOURNAL]` Prefix + `45`-Call Budget | `7m / 45c / 50t` (`240s` timeout) | `1.0 / 4096 / 16384` | **Negative Ablation (-35%):** Visible `[JOURNAL]` blocks triggered ADK continuation nudges and accelerated Turn-15 context compaction. | **`0.13`** |
| **v1.9** | Identical `v1.5` YAML configs + **Stage 2 Full Test-File Check** | `7m / 26c / 38t` (`240s` timeout) | `1.0 / 4096 / 16384` | **Controlled Verification Ablation (-35%):** Running full test files without `-k` hit missing Container A wheels (`dirty_equals`), causing false-negative patch reverts. | **`0.13`** |
| **v1.20** | **Parser-Resilient & Compaction-Immune Single-Agent** (`1a3d492e`) | `7m / 28c / 35t` (`180s` timeout) | `0.2 / 4096 / 6144` | Second-highest score (+3 tasks over `v1.9` and +2 tasks over `v1.7`), validating the 1-strike backtick fallback and missing-wheel ignore rule, while isolating the -1 task penalty of `temperature: 0.2` vs `1.0` and `get_code_neighbors` removal. | **`0.18`** |
| **v1.21** | **Gold-Standard `v1.5` Core + Backtick Fallback & Wheel Immunity** (7 tools incl. `get_code_neighbors`) | `7m / 26c / 38t` (`240s` timeout) | `1.0 / 4096 / 6144` | Grafts `v1.20`'s backtick fallback and missing-wheel ignore rule onto `v1.5`'s 26c/7m foundation. Telemetry revealed turn starvation on multi-file tasks and write_file path traversal blocks. | **`0.17`** |
| **v1.22** | **Batched Multi-Symbol Single-Agent + Workspace Path Safety** (7 tools incl. `get_code_neighbors`) | `7m / 36c / 42t` (`240s` timeout) | `1.0 / 4096 / 16384` | Expands budget to 36 calls / 42 turns within 7m envelope; multi-symbol `rg` batching, `src/httpx` + `src/ahttpx` synchronization, eliminated `write_file` `/tmp` traversal blocks, restored `max_output_tokens: 16384`. | *Pending Evaluation* |

### 3.1 Discovery 1: The Sub-Agent & Host-Skill Latency Trap (`v1.1` vs. `v1.2`)
In `v1.1`, attaching an `AgentTool` (`sub_agents/code_analyzer.yaml`) and an ADK skill directory (`skills/ast_surgeon`) caused two compounding failures:
1. **Host-vs-Container Split**: In `swegemma`, `SkillToolset` scripts execute on the *host* process, whereas the target repository lives inside an isolated Docker container (`Container A` at `/workspace`). Invoking skill scripts to inspect `/workspace` failed repeatedly.
2. **Sub-Agent Turn Starvation & Shared-Session Duplication**: Delegating localization to `code_analyzer` initiated a nested multi-turn loop that consumed 3 to 4 minutes of the shared task budget (`swegemma/budget.py`) and duplicated tool outputs in `session.events` (`adk-python#2207`), pushing the context window over `token_threshold=14336` within 2 turns. Removing `sub_agents` and `skills` in `v1.2` immediately lifted resolution rate from `0.00` to **`0.15`**.

### 3.2 Discovery 2: Reasoning Budget Sensitivity (`v1.2` vs. `v1.3`)
Between `v1.2` (`0.15`) and `v1.3` (`0.10`), reducing `thinking_budget` from `4096` to `2048` and tightening the edit deadline from Call 12 to Call 9 caused a 33% score regression. When `thinking_budget` is capped at 2,048 tokens, multi-file tracebacks in `fastapi` and `rich` cause the model to hit `MAX_TOKENS` inside `<|thought|>` before emitting a `<|tool_call|>` tag, triggering a wasted continuation-nudge turn. Restoring `thinking_budget: 4096` propelled `v1.5` to **`0.20`**.

### 3.3 Discovery 3: The Silent Google ADK `{...}` Template Interpolation Killer (`v1.4` vs. `v1.5`)
Section 5.1 of the `swegemma` harness specification notes that Google ADK interpolates `{variable_name}` placeholders in `LlmAgent.instruction` from `session.state`. If a system prompt contains unescaped curly braces `{...}` inside inline Python f-strings (`f"count={s.count(old)}"`) or JSON examples, ADK's template engine raises an unhandled `KeyError` during prompt compilation. In `v1.5` and `v1.20`, we rewrote all inline Python snippets using string concatenation (`"matches=" + str(s.count(old))`) and added an automated build-time validator (`validate_prompt_template_safety` in `scripts/build_kaggle_submission.py`) that enforces **strictly zero `{` or `}` characters** across `prompts/*.md`.

### 3.4 Discovery 4: The Prompt Over-Specification Penalty (`v1.5` vs. `v1.6`)
Between `v1.5` (`0.20`) and `v1.6` (`0.12`), expanding `prompts/system.md` by +47% (from `4,048` to `5,960` bytes) with hardcoded repository file lists (`fastapi/routing.py`, `httpx/_client.py`, `src/requests/sessions.py`, `rich/console.py`) caused a 40% relative drop. The model anchored on the exemplar filenames during Turn 1 even when the traceback pointed to unrelated modules (`fastapi/param_functions.py` or `rich/columns.py`), demonstrating that concise, dynamic-feedback rules outperform static repository maps.

### 3.5 Discovery 5: Controlled Isolation of `v1.8` & `v1.9` Regressions (`0.20` -> `0.13`)
Whereas `v1.8` (`0.13`) altered multiple variables simultaneously (adding visible `[JOURNAL]` prefixes, raising `max_tool_calls` to `45`, and modifying the tool list), `v1.9` (`0.13`) served as a **strictly controlled ablation**: `v1.9` used byte-for-byte identical `agent.yaml`, `configs/sampling.yaml`, `eval_config.yaml`, and Sections 1-2 of `prompts/system.md` as `v1.5` (`0.20`), modifying only Sections 3-4 to add a mandatory `read_file` recovery turn and a **Stage 2 Full Test-File Sibling Regression Check** (`pytest <path/to/test_file.py> --tb=short -q --no-header`) prior to `submit_patch`.

The drop from `0.20` in `v1.5` to `0.13` in both `v1.8` and `v1.9` isolated three critical harness mechanics:
1. **Container A vs. Container B Test-Wheel Asymmetry ("Verification Paralysis")**: Across the 129 public tasks, **57 of the 67 `fastapi` tasks fail `pytest` collection out-of-the-box** inside Container A because optional test wheels (`dirty_equals`, `inline_snapshot`, `annotated_doc`, `typing_inspection`, `pytest_httpbin`) are omitted from the agent sandbox image (though present in Container B). When `v1.9` mandated running the full test module without `-k` before calling `submit_patch`, valid fixes triggered `ModuleNotFoundError` or unrelated fixture failures. Quantized `gemma-4-31b-it-qat-w4a16-ct` misattributed these environment errors to its own patch, entering destructive edit-revert loops that broke previously working fixes.
2. **Colliding with the Turn-15 ADK Compaction Cliff (`14,336` tokens)**: In `v1.5`, immediate submission upon passing a targeted `-k` test allowed trajectories to terminate around Calls 10-13—safely *before* `EventsCompactionConfig(token_threshold=14336, compaction_interval=15, event_retention_size=5)` fired. In `v1.9`, adding mandatory `read_file` recovery turns and full-file `pytest` runs pushed execution past Turn 15, wiping out the early `read_file` line context right as the agent attempted post-test refinements.
3. **Orphan Text Turns & Continuation Nudges (`v1.8`)**: In `v1.8`, instructing the model to emit a visible `[JOURNAL | ...]` block after `<|thought|>` frequently caused Gemma 4 to close the assistant turn (`<|turn|>`) before emitting `<|tool_call|>`. In `swegemma/harness/agent_runner.py`, any turn without a tool call triggers an outer-loop **continuation nudge**, wasting 15-30 seconds per occurrence and inflating prompt token counts toward premature compaction.

### 3.6 The `v1.20` Architecture: Parser Resilience, One-Shot Verification & Compaction Immunity
Submission `v1.20` (`submission.zip` SHA256 `1a3d492e`) directly resolves each failure mode uncovered across `v1.0`-`v1.9` through four synergistic mechanisms:
1. **Bypassing the 25.6% vLLM `gemma4` Backtick Parser Bug via 1-Strike Python Fallback**: Empirical telemetry across `gemma-4-31b-it-qat-w4a16-ct` trajectories shows that **25.6% of `edit_file` calls** and **7.8% of `write_file` calls** fail with `"mandatory input parameters are not present"`, compared to **0.0% of `run_command` calls**. Whenever `old_string` or `new_string` contains a markdown backtick (`` ` ``)—common in `fastapi`, `rich`, and `httpx` docstrings and exception strings—vLLM's `gemma4` parser corrupts the `<|"|>` argument delimiter and swallows `old_string:`. Because the error response hides received keys, an unguarded agent repeats the identical failing call until timeout. `v1.20` enforces a strict **backtick ban** in `edit_file` and a **1-strike fallback** to an inline Python script via `run_command` (`python3 - <<'EOF'`, using `chr(96)` when backticks are required), achieving deterministic patch application.
2. **Compaction-Immune State Persistence via `/tmp/anchor.txt`**: Rather than emitting visible `[JOURNAL]` text prefixes, `v1.20` stores a 1-line localization and edit breadcrumb in `/tmp/anchor.txt` (outside `/workspace`, so `git diff` is never polluted) and prepends `cat /tmp/anchor.txt 2>/dev/null;` to verification commands. Because `event_retention_size=5` preserves the 5 most recent events across compactions, the latest `run_command` output automatically re-injects the agent's target state at **zero extra tool calls and zero parser risk**.
3. **One-Shot Combined Verification & Missing-Wheel Immunity**: Post-edit verification is consolidated into a single `run_command` (`py_compile` + minimal 3-line `python3 -c` issue reproducer + targeted `pytest -k "<test_name>" -x --tb=short -q --no-header`), explicitly instructing the agent to ignore pre-existing Container A `ModuleNotFoundError` / `ImportError` wheel failures (`dirty_equals`, `inline_snapshot`, `pytest_httpbin`) and never revert a fix whose `py_compile` and minimal reproducer succeed.
4. **Call-10 First-Edit Deadline**: Tightening the first-edit deadline from Call 12 to Call 10 guarantees that `/workspace` contains a valid, compilable patch well before Turn-15 compaction or the 7-minute container timeout.

### 3.7 Diagnostic Forensic of `v1.20` (`0.18`) vs. `v1.5` (`0.20`) & Synthesis of `v1.21`
Official evaluation of `v1.20` yielded **`0.18`**—our second-highest score across early submissions, substantially outperforming `v1.9` (`0.13`) and `v1.7` (`0.15`). Comparing `v1.20` directly with `v1.7` (`0.15`, which also evaluated low-temperature sampling at `temp: 0.4`) confirms that `v1.20`'s parser safeguards and missing-wheel immunity delivered an immediate resolution gain under low temperature.

However, `v1.20` fell short of our `v1.5` baseline (`0.20`). Forensic trace comparison isolated four specific factors that held `v1.20` back:
1. **Stochastic Reasoning Diversity**: Operating at `temperature: 0.2` (vs `1.0` in `v1.5`) reduced exploration during internal `<|thought|>` generation, occasionally locking the model into a single incorrect localization hypothesis.
2. **Loss of 1-Hop AST Navigation**: Forbidding `get_code_neighbors` at runtime stripped the agent of 1-hop dotted-symbol navigation (`node` queries), which `v1.5` used effectively alongside ripgrep.
3. **Verification Chaining Short-Circuit**: Chaining `python3 -c "<minimal issue reproducer>" && pytest ...` caused minor syntax or import errors in ad-hoc 1-line reproducers to short-circuit the shell pipeline before targeted `pytest -k` could run.
4. **Instruction Squeeze**: Expanding `prompts/system.md` to 5,681 bytes while capping thoughts at `<5 sentences` compressed reasoning on complex multi-file tasks.

In response, `v1.21` restored the `v1.5` foundation (`26c / 7m / 38t / 240s`, `temperature: 1.0`, active `get_code_neighbors`) while grafting `v1.20`'s backtick fallback and missing-wheel ignore rule.

### 3.8 Interactive Trajectory Canary Analysis (`v1.5` vs. `v1.21` vs. `v1.22`)
To diagnose why `v1.21` scored `0.17` despite combining `v1.5`'s temperature and `v1.20`'s parser rules, we conducted live interactive canary evaluations on representative benchmark tasks (`httpx_3672`, `requests_7505`, `rich_4070`, `fastapi_15661`). Forensic telemetry uncovered three mechanical root causes:
1. **vLLM Backtick & Docstring Parser Errors**: Across `rich_4070`, `requests_7505`, and `fastapi_15661`, 36 `edit_file` and `write_file` calls failed with `"mandatory input parameters are not present"` whenever docstring backticks (`` ` ``) corrupted the `<|"|>` parameter delimiter. Adding explicit instructions to never edit docstrings unnecessarily and to fall back immediately to an inline Python script via `run_command` eliminated these parser failures completely.
2. **SubprocessManager `write_file` Workspace Path Traversal Check**: When attempting quick reproduction scripts, the agent frequently called `write_file` with `/tmp/repro.py`, which is rejected by the ADK sandbox harness with `Path traversal detected: Target path '/tmp/repro.py' is outside workspace directory '/workspace'`. The agent spent 3-5 wasted turns attempting alternative `/tmp` paths. Instructing the agent to never call `write_file` on `/tmp` and instead execute inline `python3 -c "..."` commands or rely on existing repository pytest files restored immediate execution efficiency.
3. **Turn Starvation on Multi-File Repositories**: Tasks such as `httpx_3672` (requiring synchronized updates across `src/httpx/` and `src/ahttpx/`) and `requests_7505` (coordinating `src/requests/models.py` and `src/requests/utils.py`) exhausted the strict 26-call budget in 3.7-4.5 minutes before completing second-file edits. Raising `max_tool_calls` from `26` to `36` (and `max_turns` to `42`) within the proven 7-minute wall-clock cap, paired with multi-symbol batching (`rg -n "sym1|sym2"`), enabled `v1.22` to resolve multi-file tasks (`httpx_3672` `24 passed in 0.08s`, `requests_7505` `142 passed, 0 failed`) with clean zero-warning patches.

---

## 4. Zero-Token AST Graph Localization Benchmark (`ast_navigator.py` v1 vs. v2)

To quantify how effectively static repository graphs can localize defects without consuming LLM tokens or GPU time, we evaluated our standalone `scripts/ast_navigator.py` module across all **129 public tasks** (`data/tasks.jsonl` and `data/graphs/*.json`, totaling 4,287+ AST nodes per FastAPI snapshot).

### 4.1 Failure Modes of Symbol-Only AST Matching (`v1`: 41.09%)
In our initial implementation (`v1`), `extract_candidate_symbols()` extracted CamelCase and `snake_case` identifiers from the problem statement and matched them strictly against `nodes[*].id` and `nodes[*].name` via 4-tier prefix/suffix matching. Auditing the 76 missed tasks revealed three systematic blind spots:
1. **Keywords Inside Function Bodies**: Bug reports frequently cite parameter names, internal variables, or exception literals (e.g., `convert_underscores` in `fastapi/dependencies/utils.py` or `no_proxy` in `src/requests/utils.py`) that appear inside a function's implementation (`nodes[*].text`) rather than its signature name (`nodes[*].id`).
2. **Repository Packaging Prefixes**: Repositories using `src/` layouts (`src/requests/...`) or tutorial directories (`docs_src/...` in FastAPI) failed strict prefix comparisons against dotted module IDs (`requests.sessions...`).
3. **Test Helper Crowding**: Graph nodes representing test helpers (`tests.*`) shared substrings with target symbols and crowded implementation nodes out of the Top-10 window.

### 4.2 Hybrid Symbol + Source-Body BM25 & 1-Hop Call Centrality (`v2`: 67.44%)
In `ast_navigator.py` `v2`, we implemented a zero-dependency **Hybrid Symbol + Source-Body BM25/IDF Scorer** using only the Python standard library:
- **Multi-Signal Candidate Extraction**: Extracts explicit file paths (`fastapi/routing.py` -> `fastapi.routing`), markdown code spans, keyword arguments (`param=val`), decorator targets (`@app.get`), and `*Error`/`*Exception` identifiers.
- **Symbol Tier Scoring**: Assigns graduated weights to `node.id` and `node.name` matches (exact match: `+1200`, dotted module prefix: `+900`, suffix match: `+600`, case-insensitive: `+400`).
- **Source-Body IDF Scoring (`nodes[*].text`)**: Computes Inverse Document Frequency (IDF) across all function/class source bodies in the task's NetworkX graph:
  $$\text{IDF}(t) = \ln\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)$$
  Rare domain tokens appearing inside `node.text` multiply normalized term frequencies, allowing the navigator to pinpoint exact functions even when the user never names the function in the issue description.
- **1-Hop `calls` Centrality & Implementation Prioritization**: Nodes linked via directed `calls` edges to high-scoring candidates receive a `+0.15x` neighbor centrality boost, and non-test implementation nodes are prioritized ahead of `tests.*` nodes.

### Table 2: 129-Task Zero-LLM Localization Ablation (`results/ast_localization_benchmark.json`)

| Repository | Total Tasks | `v1` Symbol-Only Top-10 Hits | `v2` Hybrid AST + Body BM25 Top-10 Hits | Absolute Gain | `v2` Avg Latency (CPU) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`fastapi/fastapi`** | 67 | 23 / 67 (34.33%) | **38 / 67 (56.72%)** | **+22.39% (+15 tasks)** | 112.5 ms |
| **`Textualize/rich`** | 48 | 23 / 48 (47.92%) | **36 / 48 (75.00%)** | **+27.08% (+13 tasks)** | 34.5 ms |
| **`psf/requests`** | 13 | 6 / 13 (46.15%) | **12 / 13 (92.31%)** | **+46.16% (+6 tasks)** | 9.5 ms |
| **`encode/httpx`** | 1 | 1 / 1 (100.00%) | **1 / 1 (100.00%)** | Maintained 100% | 12.5 ms |
| **All Repositories** | **129** | **53 / 129 (41.09%)** | **87 / 129 (67.44%)** | **+26.35% (+34 tasks)** | **222.39 ms/task** |

### 4.3 Bridging Offline Graph Indexing and In-Container Runtime Execution
Why does our offline `ast_navigator.py` `v2` achieve a **67.44% Top-10 hit rate**, whereas the harness's built-in `get_code_neighbors` and `search_similar_code` tools suffer high miss rates during live agent runs? The built-in harness graph tools query raw symbol names or static embeddings without source-body IDF weighting (`nodes[*].text`) and without filtering out `tests.*` helper nodes. Consequently, in `v1.20` we translate `ast_navigator.py` `v2`'s exact two-signal mechanism—combining non-test source body keyword matching with structural AST symbol outlines—directly into a single-turn in-container `run_command` (`rg -n "<symbol>" --glob "*.py" --glob "!tests/*" | head -n 35; rg -l "<symbol>" tests/` paired with our inline Python `ast.walk` outline one-liner), while forbidding runtime calls to the uncalibrated built-in graph tools.

---

## 5. Verification Suite & Reproducible Packaging Pipeline

Our open-source repository includes a complete 38-test verification suite (`pytest` running in `1.62s` on Python 3.14) covering:
1. **`scripts/stream_parser.py` (`test_stream_parser.py`)**: Stateful fail-closed parser for `<|thought|>` and `<|channel>thought...<channel|>` blocks ensuring zero internal reasoning leakage across arbitrary chunk boundaries.
2. **`scripts/ast_navigator.py` (`test_ast_navigator.py`)**: Hybrid BM25 + AST multigraph localization tested against both mock graphs and real 4,287-node FastAPI graphs.
3. **`scripts/test_verifier.py` (`test_test_verifier.py`)**: Compresses verbose `pytest` stdout into compact `<40`-line failure digests and validates unified diffs against protected test/config paths.
4. **`scripts/build_kaggle_submission.py` (`test_build_submission.py`)**: Enforces LF-only (`\n`) line endings, POSIX `/` archive paths, `!include` target existence, allowed `GenerationConstraints` keys, zero unsafe `{...}` prompt characters, and programmatic cross-file budget and tool consistency across `agent.yaml`, `eval_config.yaml`, and `prompts/system.md`.

---

## 6. Conclusion & Future Work

SWE-Gemma AST Surgeon demonstrates that a quantized 31B open-weights model (`gemma-4-31b-it-qat-w4a16-ct`), when paired with strict single-agent budget pacing, hybrid AST + source-body localization, and a concise prompt free of templating collisions, achieves competitive autonomous bug resolution (`0.20` in `v1.5`, with `v1.22` targeting `0.24+`) without fine-tuning or multi-agent overhead. More broadly, our controlled progression from `v1.0` to `v1.22` establishes four foundational systems principles for deploying quantized tool-use agents in containerized environments:
1. **Parser-Aware Tool Design**: When quantized tool-call parsers exhibit delimiter sensitivity (such as vLLM `gemma4`'s 25.6% backtick failure rate on `edit_file`), pairing a strict character ban with a 1-strike fallback to `run_command` (`0.0%` parser failure rate) eliminates retry loops.
2. **Sandbox Asymmetry Tolerance**: When the agent execution container (Container A) lacks test-only dependencies present in the grading container (Container B), full-file regression gates cause catastrophic false-negative patch reverts (`v1.9`, `0.13`). Combining `py_compile`, a minimal inline issue reproducer, and targeted `pytest -k` while ignoring sandbox `ModuleNotFoundError`s preserves valid fixes.
3. **Zero-Turn Compaction Immunity**: Externalizing state breadcrumbs to `/tmp/anchor.txt` survives aggressive sliding-window event compaction (`14,336` tokens / `15` turns) without incurring the continuation-nudge penalties of visible `[JOURNAL]` text prefixes (`v1.8`, `0.13`).
4. **Pre-Compaction Context Headroom**: Calibrating `max_output_tokens: 16384` alongside `thinking_budget: 4096` and disciplined search limits ensures full multi-file repair bandwidth without context exhaustion.
