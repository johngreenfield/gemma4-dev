## Description:

Gemma 4 coding toolkit: pure-Python AST search, workspace session anchors, safe patching, test detection/compression, and <thought> stream parsing.

This skill is ready for commercial/non-commercial use.

## Publisher:

[johngreenfield](https://clawhub.ai/user/johngreenfield)

### License/Terms of Use:

MIT-0

## Use Case:

Developers and autonomous coding agents use this skill to localize defects, maintain compaction-immune session state, apply parser-resilient patches, and run dual-stage test verification on local or hosted Gemma 4 deployments (Ollama, llama-server, vLLM).

### Deployment Geography for Use:

Global

## Known Risks and Mitigations:

Risk: Reasoning traces can expose internal prompts or sensitive data if shown to end users.

Mitigation: Keep thought output restricted to developer-only tools and use `scripts/stream_parser.py` (`GemmaThoughtStreamParser`) for fail-closed stream isolation.

Risk: Automated code patching or test execution modifies local files or executes repository test suites.

Mitigation: All bundled Python scripts are strictly workspace-scoped with zero subprocess execution. `scripts/safe_patcher.py` enforces exact single-match replacement, optional `--workspace` containment, and pre-write `ast.parse()` syntax checking; `scripts/state_anchor.py` stores anchors inside `<workspace>/.gemma4-anchors/` with symlink protection; and `scripts/test_verifier.py` performs read-only command detection, output compression, and diff validation while delegating test execution to the host shell.

## Reference(s):

- [Competition Mechanisms & Local Model Tuning](references/competition-tuning.md)
- [Gemma 4 Hardware Sizing and VRAM Matrix](references/hardware-sizing.md)
- [ClawHub skill release page](https://clawhub.ai/johngreenfield/skills/gemma4-dev)

## Skill Output:

**Output Type(s):** [text, markdown, code, shell commands, json, guidance]

**Output Format:** [Markdown runbook, structured JSON CLI diagnostics, and surgical code patches]

**Output Parameters:** [1D]

**Other Properties Related to Output:** [Includes hybrid AST/ripgrep localization, session-scoped anchor paths, patch status reports, and dual-stage test verification summaries.]

## Skill Version(s):

2.0.2

## Ethical Considerations:

Users should review generated patches and test commands before applying them to production repositories and follow their organization's security and compliance policies.
