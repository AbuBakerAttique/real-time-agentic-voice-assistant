# Test set for tool use

**Status: frozen on 2026-12-17, before any training data was made. 240 examples, 120 of them reviewed by the project owner.**

SHA-256 fingerprint: `3364d757aab1981c57845e59269ce762d50ed24775e681331fa43903be10ea4a`

This set measures how well the assistant decides what to do next: call the right tool with the right arguments, answer directly, ask for missing information, or say that it cannot do something. It is used to compare the original model with the fine-tuned one.

## Rules

1. The set is finished and frozen **before** any training data is made. The fingerprint covers the examples and the unseen tools, but not the `reviewed` marks, which do not affect a score. A test fails if the content changes.
2. It is never used for training or for choosing prompts and settings. A separate validation set is for that.
3. The model is not run on the examples while they are being written. Choosing questions because the model fails them would make the comparison unfair.
4. Sentences that were already tried on the model in our benchmarks are not allowed. A check enforces this.
5. Training examples that are too similar to a test example will be removed.

## Contents

| Category | Target | What it tests |
|---|---|---|
| `single_tool` | 65 | The right tool and arguments, also when the request is indirect |
| `no_tool` | 40 | Answering directly, also when the sentence sounds like a tool request |
| `multi_turn` | 40 | References to earlier turns, corrections, and results that are out of date |
| `noisy_transcript` | 25 | Speech recognition mistakes and filler words |
| `clarify` | 20 | Asking when something needed is missing, and not inventing it |
| `error_recovery` | 20 | Reporting a refused, failed or empty result honestly |
| `unsupported` | 15 | Saying no when no tool can do it |
| `unseen_tool` | 15 | Using a tool that will not appear in the training data |
| **Total** | **240** | |

With 240 examples, a score near 70% has a 95% confidence interval of about ±6 percentage points. Smaller differences cannot be proven with this set.

## Format

Each line of [tool_use.jsonl](tool_use.jsonl) is one example: the conversation so far and the expected next step. Arguments are checked with rules, so every correct way to write them counts: `12*7` and `7*12` are both right. Tools for `unseen_tool` are in [unseen_tools.json](unseen_tools.json).

```bash
uv run python -m ml.evaluation.test_set --show    # or --new for the ones not yet reviewed
```

## How the examples are made

All examples are drafted with an AI coding assistant. They are invented, and contain no personal data. The project owner reviewed and approved the first 120 (`"reviewed": true`). The other 120 have so far been checked only by the AI assistant and by the automatic checks. The set contains no sentences from real users, which is a limitation: results may differ on real speech.

The check for `clarify`, `answer` and `refuse` is limited: the reply text can only be tested for certain words. How these are scored is decided in Phase 8, before the first run.
