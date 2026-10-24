# SWE-Gemma AST Surgeon: Deterministic Graph Localization, Fail-Closed Thought Parsing, and Budget-Calibrated Single-Agent Engineering on Quantized Gemma 4

**Author:** Johnathon Dominic Greenfield (Nexus Labs Solutions Ltd / OpenClaw `gemma4-dev`)  
**Competition Tracks:** Featured Leaderboard Track & Technical Paper Track  
**Primary Evaluated Checkpoint:** `google/gemma-4-31b-it-qat-w4a16-ct` (4x NVIDIA L4 24GB GPUs, vLLM `max_model_len=32768`)  
**Repository & Open-Source Toolkit:** `gemma4-dev` (`v2-competition` / `v1.5` & `v1.7`)

---

## Abstract

Autonomous software engineering (SWE) agents operating on real-world repositories face strict wall-clock timeouts, tight tool-call quotas, and multi-file dependency graphs. While multi-agent delegation hierarchies and unconstrained reasoning budgets are widely assumed to improve issue resolution, our empirical telemetry on the Kaggle **Gemma 4 Developer Agent** benchmark reveals the opposite under fixed hardware envelopes (4x NVIDIA L4 GPUs serving `gemma-4-31b-it-qat-w4a16-ct`). Multi-agent orchestration and host-side skill routing induce severe latency and turn starvation, whereas a strictly bounded single-agent loop with deterministic localization achieves rapid, reliable patch synthesis.

In this paper, we present **SWE-Gemma AST Surgeon**, an open-source, zero-dependency engineering harness and declarative ADK agent architecture. We make four concrete contributions:
1. **Leaderboard Ablation Trajectory (`0.00` to `0.20`)**: We document a controlled progression across submissions `v1.0` through `v1.7`, proving how stripping sub-agent handoff latency, enforcing a **Call-12 Edit Deadline**, maintaining a **4,096-token thinking budget**, and eliminating Google ADK `{...}` session-state template collisions propelled our zero-training agent to a **`0.20` resolution rate** (within `0.04` of 1st place on the leaderboard).
2. **Hybrid Symbol + Source-Body BM25 AST Localization (`41.09%` to `67.44%`)**: Across all 129 public benchmark tasks (`fastapi`, `rich`, `requests`, `httpx`), we show that extending static NetworkX AST graph resolution with Inverse Document Frequency (IDF) scoring over function body source text (`nodes[*].text`), 1-hop `calls` graph centrality, and implementation-over-test prioritization increases Top-10 zero-LLM localization hit rates from **41.09% (53/129)** to **67.44% (87/129)**—and **92.31% (12/13)** on `psf/requests`—at **222.39 ms/task** on a consumer CPU.
3. **The Prompt Over-Specification & Pre-Submit Gate Penalty (-40% Ablation)**: We document a negative ablation in `v1.6` (`0.12`), showing that expanding system instructions by +47% (`4,048` -> `5,960` bytes) with explicit repository file paths and mandatory pre-submit syntax gates induced severe filename anchoring bias and delayed patch submission, establishing that concise, feedback-driven instruction templates (`v1.5` / `v1.7`) outperform over-specified prompt engineering.
4. **Fail-Closed Thought Streaming & Trace Compression**: We detail our standalone standard-library modules (`stream_parser.py`, `ast_navigator.py`, `test_verifier.py`) that enforce zero `<|thought|>` tag leakage and compress verbose `pytest` tracebacks by >80% to preserve the 32,768-token vLLM context window.

---

## 1. Introduction & Operational Constraints

Evaluating open-weights language models on interactive software engineering benchmarks such as `swegemma` requires reconciling reasoning depth with strict container and hardware limits. In the competition environment, every task executes across a two-phase lifecycle:
- **Host Inference Engine**: 4x NVIDIA L4 GPUs (`96 GB` total VRAM) running vLLM (`tensor_parallel_size=4`, `max_model_len=32768`, `tool_call_parser="gemma4"`, `reasoning_parser="gemma4"`).
- **Container A (Agent Sandbox)**: An air-gapped Docker container (`network_mode="none"`, `4 GiB` RAM, `2 vCPUs`) mounting the target repository snapshot at `/workspace` with forward Git history stripped.
- **Container B (Verification Sandbox)**: A clean container that strips any agent modifications to protected test or runner configuration files (`test_*.py`, `*_test.py`, `tests/`, `conftest.py`, `pytest.ini`, `pyproject.toml`), applies the hidden `test_patch`, and grades resolution via hermetic `pytest` + JUnit XML verification.

Early experiments revealed that standard agent designs fail under these constraints not because `gemma-4-31b-it-qat-w4a16-ct` lacks coding capability, but because of **systems-level friction**: schema mismatches, sub-agent context-switching latency, natural-language queries sent to symbol-indexed graph tools, premature thinking truncation, and unhandled template interpolation collisions in Google ADK.

---

## 2. System Architecture

```mermaid
graph TD
    A["Issue Description & Problem Statement"] --> B["Gemma 4 AST Surgeon<br/>(gemma-4-31b-it-qat-w4a16-ct)"]
    B --> C["Calls 1-10: Hybrid Localization Phase<br/>rg -n, AST one-liner, get_code_neighbors, read_file"]
    C --> D{"Call 12 Hard Deadline"}
    D -->|"Must invoke edit_file"| E["Calls 12-26: Surgical Edit & Refinement Loop<br/>Targeted pytest (--tb=short -q)"]
    E --> F["Immediate submit_patch() Upon Passing Test<br/>(Container B Hermetic Pytest)"]
```

### 2.1 Model & Quantization Calibration
- **Base Checkpoint**: `google/gemma-4-31b-it-qat-w4a16-ct` (31B dense transformer, Quantization-Aware Trained at W4A16 precision, consuming ~16–18 GB VRAM across 4x L4 GPUs).
- **Sampling & Reasoning Calibration (`configs/sampling.yaml`)**:
  - `v1.5` Baseline: `temperature: 1.0`, `top_p: 0.95`, `max_output_tokens: 16384`, `thinking_config.thinking_budget: 4096`.
  - `v1.7` Low-Temperature Calibration: `temperature: 0.4`, `top_p: 0.95`, `max_output_tokens: 16384`, `thinking_config.thinking_budget: 4096`. Lowering temperature to 0.4 curbs stochastic `edit_file` line-matching drift while preserving full 4,096-token analytical thinking depth.
- **Per-Task Operational Envelope (`eval_config.yaml`)**:
  - `v1.5` Envelope: `max_tool_calls: 26`, `max_time_minutes: 7`, `max_turns: 38`, `timeout_seconds: 240`.
  - `v1.7` Envelope: `max_tool_calls: 28`, `max_time_minutes: 8`, `max_turns: 40`, `timeout_seconds: 240`. Providing +2 tool calls and +1 minute allows tasks requiring a second test refinement pass to conclude without turn starvation.

### 2.2 Surgical 7-Tool Single-Agent Design
To eliminate multi-agent handoff latency and embedding-search noise, the root agent is bound strictly to seven deterministic tools:
1. `run_command`: Sandboxed `/bin/bash` execution in `/workspace` (5,000-character stdout/stderr cap; 240s command timeout).
2. `read_file`: Windowed file inspection (capped at 150 lines / 10,000 characters per call).
3. `edit_file`: 3-tier resilient string replacement (`exact` -> `flexible` whitespace -> `regex` token matching).
4. `write_file`: File creation utility (restricted by system policy to `/tmp/repro.py` for scratch scripts).
5. `get_status`: Zero-cost budget and patch telemetry (`count_tool_call=False`).
6. `submit_patch`: Zero-cost patch extraction and loop termination trigger (`count_tool_call=False`).
7. `get_code_neighbors`: 1-hop caller/callee AST multigraph lookup indexed by dotted symbol path.

---

## 3. Empirical Leaderboard Progression & Root-Cause Ablations

Unlike synthetic benchmarks, every row in Table 1 reflects our actual submission telemetry on the official Kaggle `swegemma` rerun environment.

### Table 1: Official Kaggle Leaderboard Ablation Trajectory (`v1.0` – `v1.7`)

| Version | Architecture & Toolset | Budget (`Time / Calls / Turns`) | `thinking_budget` | Key Modification & Diagnostic Finding | Official Kaggle Score |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **v1.0** | Initial scaffold (pre-schema alignment) | Default | `4096` | Missing `!include` directives and explicit `tools:` registry list; agent executed with 0 workspace tools. | **`0.00`** |
| **v1.1** | Multi-agent (`code_analyzer` sub-agent + `skills/ast_surgeon`) | `5m / 35c / 45t` (`120s` cmd timeout) | `4096` | Ran for 6+ hours; host-vs-container `skills:` trap and `code_analyzer` sub-agent burned the 5-minute clock before `edit_file`. | **`0.00`** |
| **v1.2** | **Streamlined Single-Agent** (6 core tools + `get_code_neighbors`) | `8m / 28c / 40t` (`240s` cmd timeout) | **`4096`** | Stripped sub-agents/skills; introduced **Call-12 Edit Deadline** and `temperature: 1.0`. First major breakthrough (~13h run). | **`0.15`** |
| **v1.3** | Single-Agent + all 9 tools (`search_similar_code`, `get_code_subgraph`) | `6m / 24c / 32t` (`240s` cmd timeout) | `2048` | **Negative Ablation (-33%):** Halving `thinking_budget` to `2048` truncated complex reasoning; Call-9 deadline forced premature edits; `search_similar_code` added noise. | **`0.10`** |
| **v1.4** | Restored `v1.2` core + compact `pytest` + refinement loop | `8m / 28c / 40t` (`240s` cmd timeout) | `4096` | Unescaped `{...}` f-string in `prompts/system.md` collided with Google ADK `session.state` interpolation / VM startup failure. | **`Exception`** |
| **v1.5** | Hardened `v1.2` core (**0 `{}` braces**) + Hybrid `rg`/AST locator | `7m / 26c / 38t` (`240s` cmd timeout) | **`4096`** | **Primary Gold Standard:** Eliminated all `{` and `}` characters (`validate_prompt_template_safety`); added Turn-1 hybrid locator and post-edit refinement loop. | **`0.20`** |
| **v1.6** | `v1.5` core + Repo Architectural Maps + `py_compile` gate | `7m / 26c / 38t` (`240s` cmd timeout) | **`4096`** | **Negative Ablation (-40%):** Prompt bloat (`4,048` -> `5,960` bytes) induced filename anchoring bias; mandatory `py_compile` pre-submit gate delayed patch submission. | **`0.12`** |
| **v1.7** | Reverted `v1.5` prompt + Low Temperature (`0.4`) + Refinement Budget | `8m / 28c / 40t` (`240s` cmd timeout) | **`4096`** | Restored exact `4,048`-byte `v1.5` prompt; lowered `temperature` to `0.4` to reduce stochastic edit drift; added +2 tool calls and +1 min for 2nd-pass refinement. | *In Evaluation* |

### 3.1 Discovery 1: The Sub-Agent & Host-Skill Latency Trap (`v1.1` vs. `v1.2`)
In `v1.1`, attaching an `AgentTool` (`sub_agents/code_analyzer.yaml`) and an ADK skill directory (`skills/ast_surgeon`) caused two compounding failures:
1. **Host-vs-Container Split**: In `swegemma`, `SkillToolset` scripts execute on the *host* process, whereas the target repository lives inside an isolated Docker container (`Container A` at `/workspace`). Invoking skill scripts to inspect `/workspace` failed repeatedly.
2. **Sub-Agent Turn Starvation**: Each turn on `gemma-4-31b-it-qat-w4a16-ct` with a 4,096-token thinking budget requires ~8.5–10 seconds on 4x L4 GPUs. Delegating localization to `code_analyzer_agent` initiated a nested multi-turn loop that consumed 3 to 4 minutes of the 5-minute task budget before returning control to the root agent. Removing `sub_agents` and `skills` in `v1.2` immediately lifted resolution rate from `0.00` to **`0.15`**.

### 3.2 Discovery 2: Reasoning Budget Sensitivity (`v1.2` vs. `v1.3`)
Between `v1.2` (`0.15`) and `v1.3` (`0.10`), reducing `thinking_budget` from `4096` to `2048` and tightening the edit deadline from Call 12 to Call 9 caused a 33% score regression. When `thinking_budget` is capped at 2,048 tokens, multi-file tracebacks in `fastapi` and `rich` cause the model to hit `MAX_TOKENS` inside `<|thought|>` before emitting a `<|tool_call|>` tag, triggering a wasted continuation-nudge turn. Furthermore, exposing `search_similar_code` tempted the model to issue natural-language queries against an offline embedding index keyed strictly by dotted Python symbol paths. Restoring `thinking_budget: 4096`, the Call-12 deadline, and the 7-tool surgical list recovered full reasoning accuracy and propelled `v1.5` to **`0.20`**.

### 3.3 Discovery 3: The Silent Google ADK `{...}` Template Interpolation Killer (`v1.4` vs. `v1.5`)
Section 5.1 of the `swegemma` harness specification notes that Google ADK interpolates `{variable_name}` placeholders in `LlmAgent.instruction` from `session.state` (which populates only `{problem_description}` and `{hints}`). If a system prompt contains unescaped curly braces `{...}` inside inline Python f-strings or JSON examples, ADK's template engine can raise a runtime `KeyError` during prompt compilation. In `v1.5`, we rewrote all inline Python AST one-liners using string concatenation (`str(n.lineno)+': '+type(n).__name__`) and added an automated build-time validator (`validate_prompt_template_safety` in `scripts/build_kaggle_submission.py`) that enforces **strictly zero `{` or `}` characters** across `prompts/*.md`.

### 3.4 Discovery 4: The Prompt Over-Specification & Pre-Submit Gate Penalty (-40% Ablation: `v1.5` vs. `v1.6`)
Between `v1.5` (`0.20`) and `v1.6` (`0.12`), our leaderboard score suffered a sharp 40% relative regression. Diagnostic post-mortem of the trajectory logs uncovered two critical behavioral pathologies induced by prompt engineering over-specification:
1. **Filename Anchoring Bias from Prompt Bloat**: Expanding `prompts/system.md` by +47% (from 4,048 bytes to 5,960 bytes) with hardcoded lists of prominent repository files (`fastapi/routing.py`, `httpx/_client.py`, `src/requests/sessions.py`, `rich/console.py`) biased the model's Turn-1 search queries. Instead of following the issue description's error traces or leveraging ripgrep and AST localization, the model disproportionately inspected the hardcoded filenames even when the defect resided in unrelated modules (e.g., `fastapi/param_functions.py` or `rich/columns.py`).
2. **Delayed Patch Submission & Turn Starvation from Pre-Submit Gate**: Mandating a shell command (`python3 -m py_compile <file> && git status -s`) prior to `submit_patch` introduced an artificial barrier after successful `pytest` execution. In multiple tasks where the model fixed the defect and verified it with a passing test on call 25, the requirement to run `py_compile` and parse `git status` consumed the remaining call or clock budget, causing tasks to time out before executing `submit_patch`.
Consequently, `v1.7` completely reverts `prompts/system.md` to the exact 4,048-byte `v1.5` gold standard while testing a pure hyperparameter calibration (`temperature: 0.4`, `28 calls / 8m`).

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
- **Multi-Signal Candidate Extraction**: Extracts explicit file paths (`fastapi/routing.py` -> `fastapi.routing`), markdown code spans (`` `...` ``), keyword arguments (`param=val`), decorator targets (`@app.get`), and `*Error`/`*Exception` identifiers.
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

---

## 5. Negative Ablation Analysis: The Pitfalls of Prompt Over-Specification (`v1.6`)

In an effort to advance beyond the `0.20` resolution rate achieved by `v1.5`, `v1.6` explored adding repository architectural maps, explicit HTTPX sync/async mirroring rules, and a mandatory pre-submit syntax gate. However, empirical leaderboard evaluation revealed a sharp drop from `0.20` to `0.12` (-40% relative). Here we detail the structural reasons why these additions degraded autonomous performance.

### 5.1 Repository Architectural Maps and Filename Anchoring Bias
In `v1.6`, `prompts/system.md` was expanded by +47% with explicit file paths for `fastapi`, `rich`, `requests`, and `httpx`, along with an HTTPX `Client`/`AsyncClient` mirroring mandate. Rather than aiding localization, this addition caused:
- **Anchoring on Exemplar Files**: The model treated the exemplar files listed in the prompt as an exhaustive priority list, wasting early tool calls reading `httpx/_client.py` or `fastapi/routing.py` even when the traceback pointed to `httpx/_models.py` or `fastapi/applications.py`.
- **Distraction from Ground-Truth Dynamic Evidence**: Over-specifying static repository paths degraded the model's adherence to the hybrid ripgrep and AST localization protocol, which had delivered a 67.44% localization hit rate without manual path enumeration.

### 5.2 Pre-Submit Verification Gate Friction & Delayed Termination
`v1.6` mandated running `python3 -m py_compile <file> && git status -s` before calling `submit_patch`. While theoretically preventing syntax errors in the final patch:
- **Redundant with Targeted Testing**: In the post-edit refinement loop (Calls 12–25), syntax errors and runtime regressions are already captured directly by targeted `pytest` runs.
- **Critical Budget Consumption**: In a tight tool-call and clock budget, inserting mandatory intermediate shell commands between passing a test and submitting the patch directly caused tasks to time out or exceed the call budget before `submit_patch` could be invoked.

### 5.3 Reversion to the `v1.5` Gold Standard in `v1.7`
Recognizing that prompt conciseness is essential for maintaining model focus on dynamic environment feedback, `v1.7` strips all repository-specific hardcoding and pre-submit gates, restoring `prompts/system.md` to the exact 4,048-byte `v1.5` text (0 curly braces). `v1.7` instead isolates hyperparameter calibration: lowering `temperature` to 0.4 and expanding the execution envelope to 28 calls / 8 minutes.

---

## 6. Verification Suite & Reproducible Packaging Pipeline

Our open-source repository includes a complete 37-test verification suite (`pytest` running in `1.39s` on Python 3.14) covering:
1. **`scripts/stream_parser.py` (`test_stream_parser.py`)**: Stateful fail-closed parser for `<|thought|>` and `<|channel>thought...<channel|>` blocks ensuring zero internal reasoning leakage across arbitrary chunk boundaries.
2. **`scripts/ast_navigator.py` (`test_ast_navigator.py`)**: Hybrid BM25 + AST multigraph localization tested against both mock graphs and real 4,287-node FastAPI graphs.
3. **`scripts/test_verifier.py` (`test_test_verifier.py`)**: Compresses verbose `pytest` stdout into compact `<40`-line failure digests and validates unified diffs against protected test/config paths.
4. **`scripts/build_kaggle_submission.py` (`test_build_submission.py`)**: Enforces LF-only (`\n`) line endings, POSIX `/` archive paths, `!include` target existence, allowed `GenerationConstraints` keys, and zero unsafe `{...}` prompt characters.

---

## 7. Conclusion & Future Work

SWE-Gemma AST Surgeon demonstrates that a quantized 31B open-weights model (`gemma-4-31b-it-qat-w4a16-ct`), when paired with strict single-agent budget pacing, hybrid AST + source-body BM25 localization, and a concise prompt free of templating collisions, achieves competitive autonomous bug resolution (`0.20`) without fine-tuning or multi-agent overhead. Furthermore, our negative ablation of `v1.6` (`0.12`) provides a clear empirical warning against prompt over-specification and redundant pre-submit gates in tool-constrained agent environments. Future work evaluates the `v1.7` calibration (lower temperature + expanded refinement envelope) and cross-scale transfer across the Gemma 4 family (`31B`, `12B`, `E4B`, and `E2B`).
