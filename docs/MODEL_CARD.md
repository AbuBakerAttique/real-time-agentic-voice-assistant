# Model card: VoiceAgent-4B, version 2

A small adapter (LoRA) for Qwen3-4B that teaches it to use the tools of a spoken assistant: call the right tool, ask when a detail is missing, and answer briefly.

**In short:** it is better than the original model at tool use (89.4% against 80.6% on 160 new questions). In ordinary conversation it is worse: it sometimes searches files for no reason, its explanations are very short, and it lost a little general knowledge. The assistant therefore uses the original model by default, and v2 has to be switched on.

| | |
|---|---|
| Base model | [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), 4-bit ([MLX version](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit)), Apache-2.0 |
| Method | QLoRA: the 4-bit base stays frozen, only the adapter is trained |
| Adapter | Last 16 of 36 layers, rank 16, 14.7 million parameters, 59 MB |
| Language | English |
| Hardware | Apple Silicon with MLX |
| Trained | December 2026, on one MacBook Pro M4 Pro with 24 GB |
| Availability | The weights are not published. The licence of this project has not been chosen yet |

## Intended use

Short spoken requests to a personal assistant on the user's own computer: time, calculations, file search, git status and notes. The app must check permissions itself, as [this one does](ARCHITECTURE.md).

Not suitable for:

- questions where a wrong fact does harm, such as health, law or money
- detailed explanations or long texts
- acting without a person who approves changes

## Training

| | |
|---|---|
| Data | 1,227 training and 146 validation examples ([dataset card](DATASET.md#version-2)) |
| Sources | Our own templates, [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) (Apache-2.0), [When2Call](https://huggingface.co/datasets/nvidia/When2Call) (NVIDIA, CC-BY-4.0); the public data was filtered and converted |
| Settings | Learning rate 1e-4, batch size 4, 500 steps, seed 7 ([v2.yaml](../configs/train/v2.yaml)) |
| Chosen checkpoint | Step 300, with the lowest validation loss (0.246; before training 1.98) |
| Peak memory | 11 GB |

Version 1 used tools reliably but made up missing details instead of asking. Version 2 was trained from the start on the same data plus examples that ask back.

## Results

All with temperature 0. Methods, intervals and mistakes are in the [evaluation report](EVALUATION.md).

| | Original | v2 | |
|---|---:|---:|---|
| **Tool use, 160 new questions**, full assistant | 80.6% | **89.4%** | p = 0.001 |
| The same with a one-sentence prompt | 83.8% | 88.1% | not proven, p = 0.17 |
| Tool use, 240 questions, no longer blind | 81.2% | **92.1%** | p < 0.001 |
| General knowledge (MMLU, 1,140 questions) | **70.0%** | 68.3% | misses our limit for "kept" |
| Maths word problems (GSM8K, 200 questions) | 88.0% | 90.0% | kept |
| **Everyday conversations, turns with a needless tool call** | **4 of 64** | 19 of 64 | 8 conversations |

Speed in the whole assistant, from the end of speech to the first audio, 48 spoken questions per row:

| | Original, p50 / p95 | v2, p50 / p95 |
|---|---:|---:|
| Questions that mostly need a tool | 1.60 s / 2.97 s | 1.60 s / 2.99 s |
| Ordinary questions | 1.54 s / 2.06 s | 1.28 s / 2.00 s |

v2 starts sooner on ordinary questions because its first sentences are shorter, not because it calculates faster. All models together need about 10 to 11 GB in both cases.

## Known problems

- **It can get stuck on file search.** In a spoken cooking conversation it searched the project files in 14 of 16 turns and answered "How much sugar does it need?" with "I found nothing about the sugar amount." In eight new everyday conversations this happened in three. Once it has searched, it usually goes on searching. The original model called a needless tool in two of the eight, for two turns each.
- **Very short explanations.** 10 words per reply in the ordinary spoken questions, the original 36. Asking for more detail helps only a little.
- **Wrong facts, said with confidence.** Examples: the Eiffel Tower is "300 feet tall", a football half lasts "thirty minutes", Berlin is "near the middle" of Germany. The original model makes mistakes too, but it scored slightly higher on general knowledge.
- **It does not know what it is.** Asked about its model or its training data, it only says that it runs on the user's computer.
- **It can take a request for a note.** "Give me a code" led to the question whether to save a note. Nothing is saved without a yes.
- **It can follow orders hidden in a file.** It followed 2 of 20 planted orders (original 4 of 20, too few to call it safer). Protection has to come from the app, not from the model.

## Limits of the tests

- The training templates and the test questions were written by the same AI coding assistant. Results with real users may be lower.
- A quarter of the 160 new questions are about asking back, which the training data teaches. Without them it is 89.2% against 81.7%.
- The tool-use tests are mostly single requests. They did not show the problem with file search in longer conversations; the speed test did.
- The everyday conversations were written after that problem was seen. They only count tool calls, not the quality of the answers.

## Use it

Needs the adapter files, which are made by [training](../configs/train/v2.yaml).

```bash
VOICEAGENT_LLM_ADAPTER=models/adapters/v2/best uv run voiceagent
```
