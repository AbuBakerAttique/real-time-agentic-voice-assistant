# Real-Time Agentic Voice Assistant

A voice assistant that runs entirely on a MacBook: it listens, understands, uses tools and answers in natural speech, with **no paid APIs** and no data leaving the machine.

> **Status: early development.** A basic spoken conversation works end to end in the terminal, with the original (not yet fine-tuned) model. It can use five local tools: date and time, calculator, project file search, git status and notes. More tools, document search and long-term memory can be switched on. A fine-tuned model has been trained and beats the original in our tests; it can be switched on, but is not the default yet. You can interrupt it by speaking. A web interface shows the conversation, the tool calls, the memory and the measured results. This README describes only what exists and what is planned.

## Research question

Can parameter-efficient fine-tuning (QLoRA) of a small local LLM improve conversational understanding, tool-calling accuracy and task completion in a real-time agentic voice assistant?

The fine-tuned model, **VoiceAgent-4B-v1**, will be compared with the original model under equal conditions. Results will be published here as measured, whether or not fine-tuning helps.

## Progress

| Stage | Status |
|---|---|
| Feasibility study and licence check | ✅ Done |
| Architecture and roadmap | ✅ Done |
| Python environment with locked dependencies | ✅ Done |
| Model download script with pinned revisions | ✅ Done |
| Offline smoke tests for each model | ✅ Done |
| Base model selection (Qwen3 vs Qwen3.5) | ✅ Done |
| Continuous integration (lint and tests) | ✅ Done |
| Basic voice conversation (terminal) | ✅ Done |
| Speech and latency benchmarks ([report](benchmarks/REPORT.md)) | ✅ Done |
| First five tools with permissions and approval (typed test only) | ✅ Done |
| Agent loop with tools and spoken approval (LangGraph) | ✅ Done |
| Frozen test set for tool use ([details](eval_sets/README.md)) | ✅ Done |
| Training data v1 ([dataset card](docs/DATASET.md)) | ✅ Done |
| Baseline evaluation of the original model ([report](docs/EVALUATION.md)) | ✅ Done |
| First fine-tuned model ([results](docs/EVALUATION.md#first-fine-tuned-model-v1)): uses tools more reliably, but asks back less often | ✅ Done |
| Second fine-tuned model ([results](docs/EVALUATION.md#second-fine-tuned-model-v2)): 89.4% correct on 160 new questions, original 80.6% | ✅ Done |
| Check of general knowledge (v2 lost about 1.7 points on MMLU, none on GSM8K) | ✅ Done |
| Speed of v2 in the assistant, and [model card](docs/MODEL_CARD.md): as fast as the original, but it sometimes searches files for no reason in ordinary conversation | ✅ Done |
| Project tools with approval, Docker test box, MCP server and client, prompt injection tests ([design](docs/ARCHITECTURE.md)) | ✅ Done |
| Memory and document search (optional, `VOICEAGENT_ALL_TOOLS=true`) | ✅ Done |
| Barge-in interruption (always on in the browser version, optional in the terminal) | ✅ Done |
| Web interface: conversation, tool calls, approval by voice or button, memory, results | ✅ Done |

The full roadmap with acceptance criteria is in [PROJECT_PLAN.md](PROJECT_PLAN.md).

## What works today

A spoken conversation in the terminal: you speak, pause, and hear the answer. It remembers up to 12 recent exchanges, so follow-up questions work. Before it saves a note, it reads the note back and waits for a spoken yes; "no", silence or an unclear answer saves nothing.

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
- The base model is weak at indirect references to earlier turns: after "What is the capital of Australia?", it could not answer "What city did I ask about?". Such cases will go into the evaluation set.
- The base model sometimes answers without calling a tool it needs, for example giving the time from an earlier result.
- The fine-tuned model uses tools more reliably, but in ordinary conversation it answers very briefly and sometimes searches files for no reason. The original model is therefore the default ([model card](docs/MODEL_CARD.md)).
- English only. Long-term memory is off by default. Summaries of long conversations can lose details.

## Planned architecture

This is the target design. The voice pipeline above is built; so are the agent, its tools and the memory; so are interruption and the web interface.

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
    LLM[Qwen3-4B<br/>to be fine-tuned]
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

## How one conversation turn will work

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

## How it will decide what to do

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

## How fine-tuning will be tested

Both models answer the same frozen test set, which is written before any training data so it cannot leak into training.

```mermaid
flowchart LR
  Test[(Frozen test set)]
  Data[(Training data)] --> Train[QLoRA fine-tuning]
  Base[Qwen3-4B] --> Train
  Train --> Tuned[VoiceAgent-4B-v1]
  Base --> Eval[Same evaluation]
  Tuned --> Eval
  Test --> Eval
  Eval --> Result([Comparison of accuracy,<br/>task completion and latency])
```

## Models

| Role | Model | Licence |
|---|---|---|
| Language model (to be fine-tuned) | Qwen3-4B-Instruct-2507, 4-bit | Apache-2.0 |
| Speech-to-text | Parakeet TDT 0.6B v2 (NVIDIA, MLX) | CC BY 4.0 |
| Speech-to-text, alternative | Whisper Small (MLX) | Apache-2.0 (upstream) |
| Text-to-speech | Kokoro 82M | Apache-2.0 |
| Voice activity detection | Silero VAD | MIT |
| Embeddings | BGE-small-en-v1.5 | MIT |

Why these were chosen, with memory estimates and risks: [docs/FEASIBILITY.md](docs/FEASIBILITY.md).

## Setup

Requirements: Apple Silicon Mac, [Homebrew](https://brew.sh), about 8 GB of free disk for models and dependencies beyond the Python environment.

```bash
git clone https://github.com/AbuBakerAttique/real-time-agentic-voice-assistant.git
cd real-time-agentic-voice-assistant
./scripts/setup_macos.sh
```

The script installs the system libraries and Python environment, downloads the models (about 6 GB, one time only) and runs the tests. Add `--with-comparison` to also fetch Qwen3.5-4B (about 3 GB).

Developed on a MacBook Pro M4 Pro with 24 GB of memory.

## Talk to it

Use headphones. With `VOICEAGENT_BARGE_IN=true` you can then interrupt the assistant by speaking.
Through loudspeakers it does not listen while it speaks. macOS asks for microphone permission on the first run.

```bash
uv run voiceagent                          # speak, pause, hear the reply; Ctrl+C to stop
VOICEAGENT_ALL_TOOLS=true uv run voiceagent   # also with files, documents and memory
uv run voiceagent --web                    # talk in Chrome at http://127.0.0.1:8765
uv run python scripts/memory.py            # list or delete what it remembers
uv run python scripts/chat.py              # type instead of speaking; can use the tools
uv run python scripts/listen.py            # see what the voice activity detector hears
```

## Try the models

```bash
uv run pytest                                              # tests, with network access blocked for model tests
uv run python scripts/try_model.py tts "Hello there"       # text to speech
uv run python scripts/try_model.py stt                     # transcribe that audio
uv run python scripts/try_model.py tool "Save a note to call Sam"   # asks before saving
```

## Tech stack

**In use:** Python 3.12, uv, asyncio, LangGraph, SQLite, Qdrant, MCP, Starlette, Docker (test box only), MLX (mlx-lm, mlx-whisper, mlx-audio), QLoRA fine-tuning with our own training loop, ONNX Runtime, sounddevice, pytest, Ruff, GitHub Actions.
The web page is plain HTML, CSS and JavaScript without a framework.
**Planned:** MLflow.
practice update
## Privacy

All speech processing and inference are designed to run locally. The network is needed only to install dependencies and download models.

_Last reviewed: 2026-12-18._
