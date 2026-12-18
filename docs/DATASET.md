# Dataset card: training data v1

**Status: v1, ready for training.** Of a random sample of 100 training examples, the project owner reviewed the first 20, and the AI coding assistant read all 100. This led to natural prices ("163 euros 50"), a corrected answer about lunchtime, and four public examples being removed. The first fine-tuned model was trained on it. Version 2 is described [below](#version-2).

The data teaches a 4-billion-parameter model to decide what to do next in a spoken conversation: call the right tool, answer directly, ask for a missing detail, or say honestly that something is not possible.

| File | Examples |
|---|---|
| `train.jsonl` | 984 |
| `valid.jsonl` | 115 |
| `smoke.jsonl` | 50, taken from `train`, only to test the training code |

## Sources

| Source | Licence | Examples (train + valid) | What it adds |
|---|---|---|---|
| Our own generator ([synthetic.py](../ml/data/synthetic.py)) | Ours | 693 | Our five tools, several turns, errors, unclear speech |
| [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | Apache-2.0 | 257 | Many different tools, so the model learns to read a tool description |
| [When2Call](https://huggingface.co/datasets/nvidia/When2Call) (NVIDIA) | CC-BY-4.0 | 149 | Asking for missing details, refusing |

Changes to the public data: rows were filtered, tool names and argument types were brought to standard JSON schema, and long results were left out.

**Looked at and left out**

| Dataset | Reason |
|---|---|
| `everyday-conversations-llama3.1-2k` | Generated with Llama 3.1. The Llama licence requires a distributed model trained on such output to have a name that begins with "Llama" |
| `hermes-function-calling-v1` | Half of the requests are longer than 245 words, which is not like speech |
| `APIGen-MT-5k` | Non-commercial licence |
| `xlam-function-calling-60k` | Not used in v1. Needs an account |

## How our own examples are made

A program fills templates. The template fixes what the user wants, so the correct call is known and no language model has to guess it. Calculations are run by the assistant's real calculator, and all results have the exact format that the running assistant produces.

- About 46% of the assistant messages that the model learns are tool calls. Seeing only tool calls would teach it to call a tool for everything.
- In error examples, the wrong first call stays in the conversation but is marked `skip`. The model learns to correct it, not to make it.

## Checks

- Every learned tool call is valid for the schema of its tool, and for our tools also for the real validator.
- **No test set content.** Examples are removed when a sentence is equal to one in the [frozen test set](../eval_sets/README.md), or has a cosine similarity of 0.88 or more (bge-small-en-v1.5). This removed 40 examples. The limit was chosen by reading the closest pairs: above it they mean the same.
- The tools of the `unseen_tool` test category do not appear anywhere.
- In ToolACE, calls with a number that the user did not say are removed, because many rows invent a year or a page. This removed 416 rows.
- Replies must be fit for speech: no markdown, links or lists, and at most 70 words.
- The validation file uses other templates than the training file.
- Length: median 776 tokens, 95% below 876, longest 998. Nothing is cut off at the limit of 2,048.

## Known limits

- The generator and the test set were both drafted with the same AI coding assistant. The checks remove similar sentences, but not a similar style. Results on the test set may therefore be better than with real users.
- The templates are limited, so the model may learn their wording.
- Some general questions and answers appear in both the training and the validation file, inside longer conversations.
- The public data is synthetic too, and a reading of a sample still showed stiff replies ("Apologies, but I'm unable to ...").
- English only.

## Rebuild

```bash
uv run python -m ml.data.build --check       # build and compare with the recorded hashes
uv run python -m ml.data.build --sample 100  # print 100 random examples
```

The recipe is in [v1.json](../configs/data/v1.json). Hashes, counts and the reasons for every rejected row are in [v1.manifest.json](../configs/data/v1.manifest.json). The raw files are downloaded at these commits: ToolACE `6bda777c`, When2Call `0582f774`.

## Version 2

**Status: ready for training.** 1,227 training and 146 validation examples. The AI coding assistant read a sample of the new examples and corrected wrong ones. The project owner has not reviewed them yet.

The model trained on v1 used tools much more reliably, but on the test set it asked back in only 35% of the cases where something was missing (original model: 85%). It made up the missing detail instead. Only 21 of the 984 training examples showed our own assistant asking back. Version 2 keeps everything from v1 and adds four groups, made by [ask_back.py](../ml/data/ask_back.py):

| Group | Train | Valid | What it shows |
|---|---|---|---|
| `ask_back` | 144 | 16 | Something is missing, so the assistant asks for exactly that |
| `ask_then_do` | 33 | 4 | The user answers the question, and now the tool is called |
| `complete` | 59 | 5 | Almost the same request with everything in it, so it must not ask |
| `remark` | 23 | 3 | The user only mentions notes, files or numbers and wants nothing done |

The last two are there on purpose: with more questions alone, the model could learn to ask about everything. Tool calls are now about 41% of the learned messages.

- Examples too similar to either of the two test sets are removed. The [second test set](../eval_sets/README.md#second-set) was frozen before this data was made.
- The validation files of v1 and v2 differ, so their losses cannot be compared. 22 of the 105 validation examples of our own in v2 use a template that v1 was trained on.

```bash
uv run python -m ml.data.build --recipe v2 --check
```
