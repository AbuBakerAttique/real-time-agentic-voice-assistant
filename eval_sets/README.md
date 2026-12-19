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

## Second set

[tool_use_2.jsonl](tool_use_2.jsonl) has 160 new questions, frozen on 2026-12-19. Fingerprint: `35db609054027de49582687712eeb2efdc749f71bf3a1244a998593e1e4aa18e`

The first fine-tuned model (v1) was tested on the first set. The results showed that it invents missing details instead of asking for them, and the training data v2 is made to correct this. From then on the first set is no longer a blind test, so a second one was needed. Both are reported.

- It was written after the results of v1 were known, but before the data v2 was made, and no model was run on it before it was frozen.
- 40 of the 160 questions lack something that the assistant has to ask for (first set: 20 of 240). Others look similar but are complete, because a model that always asks back would be wrong too. The total scores of the two sets can therefore not be compared with each other.
- No question has a cosine similarity of 0.88 or more to a question in the first set or to a sentence in the training data v1. This is checked for the last user message.
- It was written by the AI coding assistant. The project owner read through all 160 questions and approved them.
- Two unclear questions (`clarify-211`, `unseen_tool-207`) were replaced on the same day, after the data v2 was made but before any model had seen the set. The new ones passed the same similarity check, also against the data v2.

| `clarify` | `single_tool` | `multi_turn` | `no_tool` | `noisy_transcript` | `error_recovery` | `unsupported` | `unseen_tool` |
|---|---|---|---|---|---|---|---|
| 40 | 35 | 22 | 20 | 13 | 10 | 10 | 10 |

```bash
uv run python -m ml.evaluation.test_set --set test2 --new
```
