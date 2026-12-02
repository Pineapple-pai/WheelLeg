# Engineering Preferences

## 1. Architecture and Root-Cause Analysis

- Before editing, understand the relevant execution flow, data ownership, module responsibilities, and existing architecture.
- Trace problems through the complete affected pipeline rather than modifying code only where symptoms appear.
- Prefer fixing underlying structural problems over adding workarounds.
- Refactor across module boundaries when necessary, but avoid unrelated rewrites and speculative abstractions.
- Consolidate duplicated implementations and remove obsolete code when the replacement is verified.
- Preserve existing interfaces, expected behavior, configuration compatibility, and physical assumptions unless the task explicitly requires changing them.
- Prefer proven, well-maintained libraries when they provide a clear advantage over custom implementations.

## 2. Robotics and Reinforcement Learning

For MuJoCo, PPO, robot dynamics, and control-related changes:

- Understand the complete relationship between the robot model, observations, actions, rewards, termination conditions, reset logic, and training pipeline before modifying their behavior.
- Distinguish problems caused by physics modeling, control implementation, reward design, numerical instability, and reinforcement learning optimization.
- Do not assume that poor training performance is caused by reward weights without supporting evidence.
- Check physical consistency before changing learning algorithms.
- Preserve joint ordering, coordinate conventions, actuator limits, gear ratios, control frequencies, and observation/action contracts unless changes are explicitly justified.
- For closed-chain mechanisms, consider constraint consistency, initialization, solver behavior, and contact conditions.
- Avoid changing multiple independent training variables simultaneously unless the experiment is explicitly designed to evaluate their combined effect.
- Prefer controlled comparisons with reproducible configurations and fixed evaluation conditions.
- Never report that training has improved without relevant evaluation evidence.
- Distinguish successful execution, physical correctness, training convergence, and actual task performance.

## 3. Test Script Management

Tests should be minimal, purposeful, and maintainable.

Before creating a test:

1. Search for existing tests or validation utilities that already cover the required behavior.
2. Reuse or extend existing tests whenever practical.
3. Create a new permanent test only when it protects a meaningful capability, invariant, or previously observed failure.
4. Avoid redundant tests, repetitive input matrices, and tests of trivial implementation details.

Classify validation code into two categories:

**Permanent tests**

- Protect important robot behavior, physical constraints, interfaces, or regression boundaries.
- Belong in the existing test directory.
- Should be concise, deterministic where practical, and maintainable.
- Replace or consolidate obsolete tests instead of accumulating new versions.

**Temporary diagnostic scripts**

- Used for one-time debugging, investigation, or experimental verification.
- Prefer existing tools or inline commands for simple diagnostics.
- If a temporary script is necessary, place it in a designated temporary directory.
- Do not scatter debug scripts throughout the repository.
- Remove temporary scripts after their purpose is fulfilled unless they have clear ongoing value.
- Do not promote temporary scripts into permanent tests without a concrete regression reason.

Do not create multiple scripts that perform substantially the same validation.

## 4. Markdown and Documentation Management

Avoid unnecessary documentation generation.

- Do not create a new Markdown file for every task, bug fix, training attempt, or investigation.
- Do not automatically generate implementation summaries, test reports, debugging notes, or completion reports as repository files.
- Report routine findings directly in the final conversation response.
- Update existing documentation when a change affects architecture, configuration, usage, or reproducibility.
- Create new documentation only when it has clear long-term value or the user explicitly requests it.
- Prefer maintaining a small number of authoritative documents over accumulating fragmented notes.
- Remove obsolete documentation when replacing an existing workflow.

Do not create files such as:

- `fix_summary.md`
- `debug_report.md`
- `test_results.md`
- `implementation_notes.md`
- `task_completed.md`

unless explicitly requested or genuinely required as maintained project documentation.

## 5. Training and Experiment Management

- Keep experimental artifacts separate from source code.
- Reuse the project's existing experiment and output directory conventions.
- Do not create new top-level directories for individual experiments when an appropriate location already exists.
- Preserve essential reproducibility information, including configuration, random seed, checkpoint identity, code revision, and relevant evaluation metrics.
- Do not retain every intermediate checkpoint or diagnostic output indefinitely.
- Avoid generating redundant plots, reports, CSV files, and logs.
- Preserve important baselines and experiment results required for meaningful comparisons.
- Do not delete valuable checkpoints, user-created experiment records, or irreplaceable training data without explicit authorization.
- Keep temporary outputs and generated files out of version control when appropriate.
- Prefer existing experiment tracking mechanisms rather than introducing parallel tracking systems.

## 6. Verification Strategy

Verify changes using the narrowest checks that establish correctness.

- Start with targeted static checks, unit tests, or focused simulations.
- Run broader validation only when changes affect shared interfaces or system-level behavior.
- Do not repeatedly rerun an already-passed broad test suite without relevant changes or failures.
- Do not launch expensive PPO training merely to verify a small code change.
- Use short smoke tests to verify execution before longer experiments.
- For control and physics changes, verify relevant physical invariants before evaluating learning performance.
- For reinforcement learning changes, distinguish smoke tests from statistically meaningful training evaluations.
- Do not claim successful convergence based only on short smoke tests.
- Required CI checks still apply.

## 7. File and Repository Hygiene

- Before creating files, check whether existing files can be reused.
- Follow the current repository structure and naming conventions.
- Avoid filenames such as `final_v2`, `fixed_new`, `test_latest`, or `debug_final`.
- Keep source code, permanent tests, temporary diagnostics, configuration files, and generated artifacts logically separated.
- Remove obsolete generated files and temporary diagnostics created during the current task.
- Do not delete unrelated files or user-owned data.
- Do not modify Git history, reset branches, force-push, or discard user changes without explicit authorization.
- Do not create Git commits unless requested.
- Keep the final repository state clean and understandable.

## 8. Task Execution

- Work directly by default.
- Understand the affected system before editing.
- Implement the authorized change end to end.
- Ask questions only when a missing decision materially affects scope, correctness, or safety.
- Avoid unnecessary subagents for linear tasks.
- Use fresh sessions when long-running work has substantially diverged or repeated context compaction has degraded clarity.
- Provide self-contained handoff information when transferring unfinished work.
- Run parallel sessions only when their changes do not conflict.
- Integrate and verify changes before reporting completion.

## 9. Communication

Communicate concisely in Chinese.

For routine tasks, the final response should explain:

1. What changed.
2. Why the change addresses the problem.
3. What verification was performed and its result.
4. Any remaining limitations or risks.

Do not create a Markdown report solely to communicate task results.

Keep explanations proportional to task complexity.

When the task involves PPO training or robot dynamics, clearly distinguish verified facts from hypotheses.

## 10. Default Principle

Prefer a clean, understandable, reproducible engineering solution over accumulating scripts, documentation, abstractions, and experimental artifacts.

Create only what is necessary.

Reuse what already exists.

Remove temporary artifacts after use.

Preserve valuable experimental evidence.

Do not sacrifice correctness, reproducibility, or meaningful regression protection merely to reduce file count.
## 11. Engineering Understanding

The user is learning robotics and reinforcement learning engineering.

For nontrivial changes involving robot physics, control algorithms, reinforcement learning, or system architecture:

- Explain the root cause in terms of the underlying engineering principles.
- Identify the relevant code execution path and the responsibilities of the affected modules.
- Explain why the chosen solution is preferable to reasonable alternatives.
- Highlight important equations, assumptions, or invariants when they materially affect the implementation.
- Explain how the user can independently verify the fix.
- Distinguish observed evidence from engineering hypotheses.
- Keep explanations focused on understanding rather than generating lengthy reports.
- Provide these explanations in Chinese in the final conversation response, not in newly created Markdown files.