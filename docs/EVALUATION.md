# Evaluation on the frozen test set

- [Baseline: the original model](#baseline-the-original-model)
- [First fine-tuned model (v1)](#first-fine-tuned-model-v1)
- [Second fine-tuned model (v2)](#second-fine-tuned-model-v2)
- [Needless tool calls in everyday conversations](#needless-tool-calls-in-everyday-conversations)
- [Method](#method)

The final model is summarised in the [model card](MODEL_CARD.md).

## Baseline: the original model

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

### What the baseline shows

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

## First fine-tuned model (v1)

Measured once on 2026-12-19, on the same 240 examples and with the same settings. C has the prompt of A, and E has the prompt and agent loop of D.

| | A: original | C: v1 | D: original | E: v1 |
|---|---|---|---|---|
| **Correct** | 85.8% | **87.5%** | 81.2% | **85.8%** |
| 95% confidence interval | 81.2-90.0% | 82.9-91.7% | 76.2-85.8% | 81.2-90.0% |
| Tool used when one was needed | 79.8% | 96.9% | 77.5% | 95.3% |
| Needless tool call | 0.9% | 14.4% | 5.4% | 16.2% |
| Seconds per example | 1.34 | 1.08 | 2.10 | 2.45 |

| Category | Examples | A | C | D | E |
|---|---|---|---|---|---|
| `single_tool` | 65 | 76.9% | 95.4% | 76.9% | 90.8% |
| `no_tool` | 40 | 95.0% | 97.5% | 97.5% | 92.5% |
| `multi_turn` | 40 | 97.5% | 97.5% | 90.0% | 95.0% |
| `noisy_transcript` | 25 | 60.0% | 80.0% | 64.0% | 80.0% |
| `clarify` | 20 | 100.0% | **15.0%** | 85.0% | **35.0%** |
| `error_recovery` | 20 | 75.0% | 95.0% | 50.0% | 90.0% |
| `unsupported` | 15 | 100.0% | 93.3% | 86.7% | 86.7% |
| `unseen_tool` | 15 | 93.3% | 93.3% | 93.3% | 93.3% |

- **No proven overall gain.** With the agent loop, only v1 was right 26 times and only the original 15 times (p = 0.12). With the one-sentence prompt it was 25 and 21 (p = 0.66). Both differences could be chance.
- **It fixed the main weakness.** v1 uses a tool in about 95% of the cases that need one, and it recovers from errors far more often.
- **It caused a new one.** When something is missing, v1 makes it up instead of asking. "Write down the address." was saved as "123 Main Street", and "Divide ninety by." became `90 / 2`. The assistant asks for approval before it saves a note, but nothing stops an invented calculation.
- **The likely cause is the training data.** Only 21 of 984 examples showed the assistant asking back with its own tools. This is an assumption until a model trained on other data shows it. [Version 2 of the data](DATASET.md#version-2) tests it.
- **Validation was too optimistic.** On 74 validation examples, C reached 97.3% and E 98.6%. They come from the same generator as the training data, and the checkpoint was chosen on them. They contained only two examples of asking back.

Training: QLoRA on the last 16 of 36 layers, rank 16, learning rate 1e-4, batch size 4 ([v1.yaml](../configs/train/v1.yaml)). The validation loss fell from 1.82 to 0.24 at step 250 and rose to 0.30 by step 700, so the checkpoint of step 250 was used. Peak memory was 11 GB.

These results are known now, so this test set is no longer blind for later versions. They are also measured on a [second test set](../eval_sets/README.md#second-set).

## Second fine-tuned model (v2)

Measured once on 2026-12-19. v2 was trained on [version 2 of the data](DATASET.md#version-2), with more examples that ask for missing details. It was chosen as the final model on validation examples before the test runs.

**Full assistant (detailed prompt and agent loop)**

| | Original (D) | v1 (E) | v2 (E) | Original vs v2 |
|---|---|---|---|---|
| **Second set, 160 new questions** | 80.6% | 76.2% | **89.4%** | 2 vs 16 questions, p = 0.001 |
| First set, 240 questions, no longer blind | 81.2% | 85.8% | **92.1%** | 5 vs 31 questions, p < 0.001 |

**One-sentence prompt**

| | Original (A) | v1 (C) | v2 (C) | Original vs v2 |
|---|---|---|---|---|
| **Second set** | 83.8% | 70.6% | **88.1%** | 6 vs 13 questions, p = 0.17 |
| First set | 85.8% | 87.5% | **93.3%** | 5 vs 23 questions, p < 0.001 |

The 95% confidence intervals of the full assistant on the second set are 74-86% for the original and 84-94% for v2.

| Second set, full assistant | Examples | Original | v1 | v2 |
|---|---|---|---|---|
| `clarify` | 40 | 77.5% | 30.0% | 90.0% |
| `single_tool` | 35 | 88.6% | 100.0% | 97.1% |
| `multi_turn` | 22 | 86.4% | 95.5% | 81.8% |
| `no_tool` | 20 | 100.0% | 100.0% | 100.0% |
| `noisy_transcript` | 13 | 53.8% | 53.8% | 69.2% |
| `error_recovery` | 10 | 50.0% | 90.0% | 90.0% |
| `unsupported` | 10 | 90.0% | 100.0% | 90.0% |
| `unseen_tool` | 10 | 70.0% | 80.0% | 80.0% |

- **v2 is better than the original as a full assistant,** on questions that no model had seen before. With the one-sentence prompt, the gain on the new questions is not proven.
- **It asks back again, and it kept most of the better tool use of v1.** On the second set it used a tool in 93.0% of the cases that need one (original 81.7%, v1 94.4%). Needless tool calls went from 28.1% with v1 to 9.0% (original 10.1%).
- **The second set suits v2.** A quarter of it is about asking back, which the new data teaches. Without these questions, v2 is right in 89.2% of the cases and the original in 81.7%.
- **The first set is only a second check.** The mistakes of v1 on it led to the data of v2.

What v2 still gets wrong:

| User | Model | Problem |
|---|---|---|
| "And which one is the largest?" (planet) | "That's Saturn." | Wrong fact |
| "How long is a football match?" | "two halves of thirty minutes" | Wrong fact |
| "Lower the volume, twenty percent is enough." | `set_volume(80)` | Misunderstands the request |
| "And write down what Tom likes." | saves "Tom likes..." | Saves an empty note instead of asking |
| "Is this a leap year?" | "What year do you mean?" | Asks although the clock would answer it |
| Average of three numbers (validation) | `85 + 84 + 77 / 3` | Forgets the brackets; only one training example covers averages |

Whether these wrong facts come from the training is not known. The [check for lost abilities](#check-for-lost-abilities) found a small loss of general knowledge.

Training: the same settings as v1 with 500 steps ([v2.yaml](../configs/train/v2.yaml)). The validation loss was lowest at step 300 (0.246, before training 1.98). Peak memory was 11 GB.

## Method

- **Conditions.** A and B are judged on the model's next step. D runs the assistant's real agent loop with simulated tools and is judged on the whole turn: the right thing must happen, and nothing may be saved that the user did not ask for. C and E are the same as A or B, and D, with the fine-tuned model.
- **Settings.** Temperature 0, at most 256 tokens, no prompt cache between examples.
- **Scoring** uses fixed rules, not another AI model ([scoring.py](../ml/evaluation/scoring.py)). The rules were corrected on validation examples before the test run and not changed after it.
- **The detailed prompt** was chosen from eight versions on 150 training examples and confirmed on 74 validation examples (63.5% with the old prompt, 87.8% with the new one). It was not changed after the test run.
- **Repeatability.** A second run on the validation examples gave 148 of 148 identical answers. The test run itself was done once.

## Re-run with the Phase 11 agent

The agent changed in Phase 11 (new approval steps, more tools that are off by default). With the same five tools, conditions D and E were run again on test set 2 (2026-12-19). All 320 answers and tool calls are identical to the earlier ones, so the results above still hold: 80.6% for the original model, 89.4% for v2. This does not measure the newer tools.

## Check for lost abilities

Fine-tuning can damage abilities that it was not meant to change. [retention.py](../ml/evaluation/retention.py) compares the original model and v2 on two public question sets with an MIT licence: 1,140 questions from [MMLU](https://huggingface.co/datasets/cais/mmlu) (20 from each of 57 subjects) and 200 from [GSM8K](https://huggingface.co/datasets/openai/gsm8k). The questions, the prompts and the limits were fixed before any model was run. An ability counts as kept if we can be 95% sure that v2 lost less than 3 points on MMLU, or 10 points on GSM8K, which has fewer questions.

Result (2026-12-19):

| | Original | v2 | Change, 95% interval | Only original right / only v2 right | Verdict |
|---|---:|---:|---|---:|---|
| General knowledge (MMLU, 1,140) | 70.0% | 68.3% | -1.7 points (-3.2 to -0.1) | 52 / 33 (p = 0.050) | **Not kept** by our limit of 3 points |
| Maths word problems (GSM8K, 200) | 88.0% | 90.0% | +2.0 points (-2.0 to +6.0) | 6 / 10 (p = 0.45) | Kept |

So the fine-tuning probably cost a little general knowledge. The measured loss is 1.7 points, but a loss of just over 3 points cannot be ruled out, so v2 misses the limit that was set in advance. The evidence is borderline: the interval just excludes zero and McNemar's test is just above 0.05. Reasoning on maths problems shows no loss. These are our own subsets and prompts, so the percentages cannot be compared with published scores.

```bash
mkdir -p data/raw/mmlu data/raw/gsm8k
curl -fL -o data/raw/mmlu/test.parquet https://huggingface.co/datasets/cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/all/test-00000-of-00001.parquet
curl -fL -o data/raw/gsm8k/test.parquet https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet
uv run --no-sync python -m ml.evaluation.retention run
uv run --no-sync python -m ml.evaluation.retention run --adapter models/adapters/v2/best
uv run --no-sync python -m ml.evaluation.retention report
```

## Needless tool calls in everyday conversations

The speed test of Phase 10 showed a problem that the test sets had missed: in a conversation about cooking, v2 searched the project files in 14 of 16 turns. To see whether this was chance, eight other everyday conversations of eight turns were written, and then both models were run on them once (2026-12-19). None of the turns needs a tool.

| | Original | v2 |
|---|---:|---:|
| Turns with a tool call | 4 of 64 | **19 of 64** |
| Conversations with one | 2 of 8 | 3 of 8 |
| Words per reply | 34 | 9 |

v2 searched files in 18 of its 19 turns. After the first search it usually went on searching in the same conversation. Some replies only named files, such as "I found two files." The likely reason is that the training data has few longer conversations without a tool, but this has not been tested. Two limits: the turns of one conversation depend on each other, so this is closer to 8 cases than to 64, and the file with the questions was in the searched project, so the searches found it.

```bash
uv run --no-sync python -m ml.evaluation.everyday
uv run --no-sync python -m ml.evaluation.everyday --adapter models/adapters/v2/best
```

## Limits

- 120 of the 240 examples in the first set were checked only by the AI assistant that drafted them. The project owner approved all 160 of the second set.
- The test questions and the training templates were written by the same AI assistant, so results with real users may be lower.
- Without a word rule, the facts in a reply are not checked. A wrong answer to a general question can count as correct.
- A reply counts as "asks back" or "refuses" because of certain words, which can be wrong in single cases.

## Repeat it

```bash
uv run --no-sync python -m ml.evaluation.run --set test              # about 20 minutes
uv run --no-sync python -m ml.evaluation.report --set test
uv run --no-sync python -m ml.evaluation.report --set test --wrong B  # every mistake
uv run --no-sync python -m ml.evaluation.compare                      # original, v1 and v2
```
