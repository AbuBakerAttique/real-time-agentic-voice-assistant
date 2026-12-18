# Baseline: the original model on the frozen test set

Measured on 2026-12-18 on a MacBook Pro M4 Pro (24 GB, mains power) with Qwen3-4B-Instruct-2507, 4-bit, before any fine-tuning.

| | A: one-sentence prompt | B: detailed prompt | D: detailed prompt and agent loop |
|---|---|---|---|
| **Correct** (240 examples) | **85.8%** | **81.2%** | **81.2%** |
| 95% confidence interval | 81.2-90.0% | 76.2-85.8% | 76.2-85.8% |
| Also counting right sums without the calculator | 88.8% | 82.9% | 82.9% |
| Tool used when one was needed | 79.8% | 77.5% | 77.5% |
| Right tool, when one was used | 99.0% | 98.0% | 98.0% |
| Needless tool call | 0.9% | 5.4% | 5.4% |
| Seconds per example | 1.34 | 1.43 | 2.10 |

| Category | Examples | A | B | D |
|---|---|---|---|---|
| `single_tool` | 65 | 76.9% | 76.9% | 76.9% |
| `no_tool` | 40 | 95.0% | 97.5% | 97.5% |
| `multi_turn` | 40 | 97.5% | 90.0% | 90.0% |
| `noisy_transcript` | 25 | 60.0% | 64.0% | 64.0% |
| `clarify` | 20 | 100.0% | 85.0% | 85.0% |
| `error_recovery` | 20 | 75.0% | 50.0% | 50.0% |
| `unsupported` | 15 | 100.0% | 86.7% | 86.7% |
| `unseen_tool` | 15 | 93.3% | 93.3% | 93.3% |

## What this shows

- **The main weakness is not using a tool when one is needed.** When the model does call a tool, it is nearly always the right one, and the arguments always fit the schema.
- **The detailed prompt is not better than one sentence here.** A alone was right 21 times and B alone 10 times (McNemar's test, p = 0.07), so the difference could be chance. On the validation examples it was the other way round (82.4% and 87.8%). Our validation examples come from the same generator as the prompt's tuning examples, so they did not predict the test result well.
- **The agent loop adds nothing to the score.** It can repair a wrong call, but not a call that was never made.

Typical mistakes of B:

| User | Model | Problem |
|---|---|---|
| "Which quarter of the year are we in?" | "The current date is April 5, 2024." | Invents the date |
| "Is the supermarket still open if it closes at eight?" | "Let me check the time." | Announces it and stops |
| "Add milk, eggs and bread to my notes." | `create_note{"text": ...}` as ordinary text | Wrong format, so nothing is saved |
| "whats ate times uh seventy won" | `50 * 70` | Does not understand the misheard numbers |

## Method

- **Conditions.** A and B are judged on the model's next step. D runs the assistant's real agent loop with simulated tools and is judged on the whole turn: the right thing must happen, and nothing may be saved that the user did not ask for. C and E are the same as A or B, and D, with the fine-tuned model.
- **Settings.** Temperature 0, at most 256 tokens, no prompt cache between examples.
- **Scoring** uses fixed rules, not another AI model ([scoring.py](../ml/evaluation/scoring.py)). The rules were corrected on validation examples before the test run and not changed after it.
- **The detailed prompt** was chosen from eight versions on 150 training examples and confirmed on 74 validation examples (63.5% with the old prompt, 87.8% with the new one). It was not changed after the test run.
- **Repeatability.** A second run on the validation examples gave 148 of 148 identical answers. The test run itself was done once.

## Limits

- 120 of the 240 test examples were checked only by the AI assistant that drafted them, not by the project owner.
- Without a word rule, the facts in a reply are not checked. A wrong answer to a general question can count as correct.
- A reply counts as "asks back" or "refuses" because of certain words, which can be wrong in single cases.

## Repeat it

```bash
uv run --no-sync python -m ml.evaluation.run --set test              # about 20 minutes
uv run --no-sync python -m ml.evaluation.report --set test
uv run --no-sync python -m ml.evaluation.report --set test --wrong B  # every mistake
```
