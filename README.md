# Real-Time Agentic Voice Assistant

A voice assistant that runs entirely on a MacBook: it listens, understands, uses tools and answers in natural speech, with **no paid APIs** and no data leaving the machine.

| Talk: tools, and a question before anything is saved | Results: charts read from the test files |
|---|---|
| ![A conversation in the browser. The assistant asks for permission before it saves a note.](docs/images/talk.png) | ![Bar charts that compare the original model with two fine-tuned versions.](docs/images/results.png) |

- **Talks naturally:** speak, pause, hear the answer about 1.5 seconds after you stop. Interrupt it by speaking.
- **Uses tools:** time, calculator, notes, files, git, document search, tests in a Docker box. Anything that changes something needs your yes, by voice or button.
- **Remembers:** facts about you and past conversations, stored on your Mac, which you can see and delete.
- **Fine-tuned and measured:** a QLoRA adapter for a 4B model, compared with the original on frozen test sets, including where it got worse.

## Did fine-tuning help?

The research question: can QLoRA fine-tuning of a small local LLM make a voice assistant better at using tools?

| | Original Qwen3-4B | Fine-tuned (v2) |
|---|---:|---:|
| **Tool use, 160 new questions** | 80.6% | **89.4%** (p = 0.001) |
| General knowledge (MMLU, 1,140 questions) | **70.0%** | 68.3% |
| Maths word problems (GSM8K, 200 questions) | 88.0% | 90.0% (not proven) |
| **Everyday chat, replies with a needless tool call** | **4 of 64** | 19 of 64 |

**Yes for tools, no for ordinary conversation.** The fine-tuned model calls the right tool more often and asks back when a detail is missing. But it also searches files when nobody asked, and its explanations are very short. The original model therefore stays the default. The v2 weights are not published yet.

The tool test was frozen before its training data was made. The first version (v1) got worse at asking back, which is why there is a v2. Everything, including the failures: [evaluation report](docs/EVALUATION.md), [model card](docs/MODEL_CARD.md), [training data](docs/DATASET.md).

## How it works

```mermaid
flowchart LR
  Mic([Microphone<br/>16 kHz]) --> VAD[Silero VAD<br/>+ end-of-turn detection]
  VAD -->|utterance| STT[Loudness check<br/>+ Parakeet]
  STT --> LLM[Qwen3-4B<br/>with conversation history]
  LLM -->|tokens| Chunk[Sentence<br/>chunker]
  Chunk -->|sentences| TTS[Kokoro]
  TTS -->|audio queue| Spk([Speaker])
```

- **Streaming between the LLM and speech:** each sentence is turned into speech as soon as it is written, while the LLM writes the next one. The answer starts playing before the whole reply exists. Speech recognition is not streaming here: each finished utterance is transcribed as one batch.
- **Never blocks the microphone:** the models run on worker threads, and an asyncio event loop keeps reading audio.
- **Recovers from failures:** if speech recognition, the LLM or text-to-speech fails, the error is logged, the turn is dropped and the assistant listens again. `uv run voiceagent --fail-once llm` demonstrates it.
- **Ignores non-speech:** a 2-minute live test of silence and typing produced no replies.
- **Ignores quiet background voices:** speech more than 12 dB below the user's recent turns is not answered.
- **Reuses what the LLM has already read:** the KV cache is kept between turns, so only the new message is processed (prompt caching).

### Measurements

M4 Pro with 24 GB, on mains power, with the original model before fine-tuning:

| | Result | Target |
|---|---|---|
| End of speech to first audio, p50 / p95 | 1.44 s / 2.14 s | p50 under 2.5 s |
| The same when the reply uses a tool | 1.64 s / 3.11 s | not set |
| LLM time to first token, p50 | 52 ms (891 ms before prompt caching) | under 500 ms |
| LLM speed, p50 | 86 tokens/s | at least 25 |
| Peak memory, all models loaded | 9.9 GB | under 16 GB |

| Word error rate (lower is better) | Whisper Small | Parakeet 0.6B v2 |
|---|---|---|
| Clean read speech | 3.5% | 2.0% |
| Cafeteria noise as loud as the speaker | 14.8% | 6.9% |
| Accented conversations | 25.5% | 17.3% |

Parakeet replaced Whisper because of these results. The read speech favours it, because it was trained on other recordings from the same collection.

End-to-end latency comes from 48 questions spoken by a synthetic voice, without microphone and speaker delay. All results, methods, limits and the commands to repeat them are in the **[benchmark report](benchmarks/REPORT.md)**.

**Current limitations**

- In a busy place, voices nearby that are almost as loud as the user can still trigger a reply.
- In the terminal you can interrupt it only with headphones, and only with `VOICEAGENT_BARGE_IN=true`. The browser version (`voiceagent --web`) removes the assistant's own voice from the microphone. In one test of about 5 minutes through the MacBook speakers it never interrupted itself; other speakers and rooms were not tested.
- Occasional slow turn, only without `VOICEAGENT_ALL_TOOLS=true`: after 12 remembered exchanges the oldest four are dropped, and the LLM must read the shortened history again (about 840 ms to the first token in the benchmark, and up to 2.4 s with tool results in the history).
- The base model is weak at indirect references to earlier turns: after "What is the capital of Australia?", it could not answer "What city did I ask about?".
- The base model sometimes answers without calling a tool it needs, for example giving the time from an earlier result.
- The fine-tuned model uses tools more reliably, but in ordinary conversation it answers very briefly and sometimes searches files for no reason. The original model is therefore the default ([model card](docs/MODEL_CARD.md)).
- English only. Long-term memory is off by default. Summaries of long conversations can lose details.

### The whole system

```mermaid
flowchart LR
  subgraph Browser["Web interface"]
    Mic([Microphone])
    Spk([Speaker])
  end

  subgraph Mac["Backend: everything runs locally on the Mac"]
    VAD[Silero VAD<br/>is someone speaking?]
    STT[Parakeet<br/>speech to text]
    Agent[Agent<br/>LangGraph]
    LLM[Qwen3-4B<br/>original or fine-tuned]
    TTS[Kokoro<br/>text to speech]
    Tools[Tools<br/>with permissions]
    Memory[(Memory<br/>SQLite + Qdrant)]
  end

  Mic --> VAD --> STT --> Agent
  Agent <--> LLM
  Agent <--> Tools
  Agent <--> Memory
  Agent --> TTS --> Spk
  VAD -. user interrupts .-> TTS
```

Details, diagrams and the security model: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### One conversation turn

Interruption ("barge-in") means: if you start talking while it is speaking, it stops and listens. In the terminal this needs headphones; the browser version also works through the MacBook speakers.

```mermaid
stateDiagram-v2
  [*] --> Idle
  Idle --> Listening: start
  Listening --> Thinking: you stop speaking
  Thinking --> AwaitingApproval: sensitive action
  AwaitingApproval --> Thinking: you approve or deny
  Thinking --> Speaking: first audio ready
  Speaking --> Listening: finished, or you interrupt
```

### Deciding what to do

The model only proposes a tool call. Code validates it and enforces permissions.

```mermaid
flowchart TD
  Say([What you said]) --> Decide{Model decides}
  Decide -->|no tool needed| Reply([Spoken reply])
  Decide -->|unclear| Ask([Asks you to clarify])
  Decide -->|tool call| Valid{Arguments valid?}
  Valid -->|no| Decide
  Valid -->|yes| Risk{Sensitive action?}
  Risk -->|yes| Approve{You approve?}
  Risk -->|no| Run[Run tool with a time limit]
  Approve -->|yes| Run
  Approve -->|no| Decide
  Run -->|result or error| Decide
```

### Testing the fine-tuning

Both models answer the same frozen test questions, and the questions do not appear in the training data.

```mermaid
flowchart LR
  Test[(Frozen test set)]
  Data[(Training data)] --> Train[QLoRA fine-tuning]
  Base[Qwen3-4B] --> Train
  Train --> Tuned[Fine-tuned adapter]
  Base --> Eval[Same evaluation]
  Tuned --> Eval
  Test --> Eval
  Eval --> Result([Comparison of accuracy,<br/>task completion and latency])
```

## Models

| Role | Model | Licence |
|---|---|---|
| Language model (fine-tuned with QLoRA) | Qwen3-4B-Instruct-2507, 4-bit | Apache-2.0 |
| Speech-to-text | Parakeet TDT 0.6B v2 (NVIDIA, MLX) | CC BY 4.0 |
| Speech-to-text, alternative | Whisper Small (MLX) | Apache-2.0 (upstream) |
| Text-to-speech | Kokoro 82M | Apache-2.0 |
| Voice activity detection | Silero VAD | MIT |
| Embeddings | BGE-small-en-v1.5 | MIT |

Why these were chosen, with memory estimates and risks: [docs/FEASIBILITY.md](docs/FEASIBILITY.md).

## Setup

Requirements: Apple Silicon Mac, [Homebrew](https://brew.sh), about 8 GB of free disk for models and dependencies beyond the Python environment. Docker is needed only for the tool that runs tests.

```bash
git clone https://github.com/AbuBakerAttique/real-time-agentic-voice-assistant.git
cd real-time-agentic-voice-assistant
./scripts/setup_macos.sh
```

The script installs the system libraries and Python environment, downloads the models (about 6 GB, one time only) and runs the tests. Add `--with-comparison` to also fetch Qwen3.5-4B (about 3 GB).

Developed on a MacBook Pro M4 Pro with 24 GB of memory.

## Talk to it

```bash
VOICEAGENT_ALL_TOOLS=true uv run voiceagent --web   # then open http://127.0.0.1:8765 in Chrome
```

Press **Start** and allow the microphone. Try "What is 18 percent of 240?", "Save a note to call Sam on Monday", or interrupt a long story.

More ways to start it:

```bash
uv run voiceagent                          # in the terminal; use headphones; Ctrl+C to stop
VOICEAGENT_BARGE_IN=true uv run voiceagent    # the same, and you can interrupt it
uv run python scripts/chat.py              # type instead of speaking
uv run python scripts/memory.py            # list or delete what it remembers
uv run python scripts/listen.py            # see what the voice activity detector hears
```

Without `VOICEAGENT_ALL_TOOLS=true` it has only the five tools of the published tests (time, calculator, file search, git status, notes) and keeps no long-term memory.

## Try the models

```bash
uv run pytest                                              # tests, with network access blocked for model tests
uv run python scripts/try_model.py tts "Hello there"       # text to speech
uv run python scripts/try_model.py stt                     # transcribe that audio
uv run python scripts/try_model.py tool "Save a note to call Sam"   # asks before saving
```

## Tech stack

Python 3.12, uv, asyncio, LangGraph, MCP, Starlette, SQLite, Qdrant, MLX (mlx-lm, mlx-whisper, mlx-audio), QLoRA with our own training loop, ONNX Runtime, sounddevice, Docker (test box only), pytest, Ruff, GitHub Actions. The web page is plain HTML, CSS and JavaScript without a framework.

## Documents

| | |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Design, security model and the reasons for each choice |
| [Evaluation report](docs/EVALUATION.md) | Original model, v1 and v2, with intervals and mistakes |
| [Benchmark report](benchmarks/REPORT.md) | Speed, speech recognition, interruption |
| [Model card](docs/MODEL_CARD.md), [dataset card](docs/DATASET.md) | The fine-tuned adapter and its training data |
| [Feasibility study](docs/FEASIBILITY.md) | Models and licences that were considered |
| [Project plan](PROJECT_PLAN.md) | The 15 phases and their acceptance criteria |

## Privacy

All speech processing and inference run on your Mac. The network is needed only to install dependencies and download models. The assistant does not save audio. Notes, and with `VOICEAGENT_ALL_TOOLS=true` also facts and conversations, are stored in `storage/` on your Mac.

## Licence

The code is under the [Apache License 2.0](LICENSE). The models and public datasets are not part of it and keep their own licences, listed [above](#models) and in the [dataset card](docs/DATASET.md).
