# Real-Time Agentic Voice Assistant

A voice assistant that runs entirely on a MacBook: it listens, understands, uses tools and answers in natural speech, with **no paid APIs** and no data leaving the machine.

> **Status: early development.** A basic spoken conversation works end to end in the terminal, with the original (not yet fine-tuned) model. Tools, memory, interruption and the web interface are not built yet, and no model has been fine-tuned. This README describes only what exists and what is planned.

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
| Speech and latency benchmarks | 🔄 In progress: speech recognition accuracy, LLM and text-to-speech latency measured |
| Tool calling | ⬜ Planned |
| Dataset pipeline | ⬜ Planned |
| Baseline evaluation, QLoRA fine-tuning, comparison | ⬜ Planned |
| MCP, memory and RAG, barge-in interruption | ⬜ Planned |
| Web interface | ⬜ Planned |

The full roadmap with acceptance criteria is in [PROJECT_PLAN.md](PROJECT_PLAN.md).

## What works today

A spoken conversation in the terminal: you speak, pause, and hear the answer. It remembers up to 12 recent exchanges, so follow-up questions work.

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
- **Ignores non-speech:** a 2-minute live test of silence and typing produced no replies (recorded with Whisper, before the switch to Parakeet).
- **Ignores quiet background voices:** speech more than 12 dB below the user's recent turns is not answered.

- **Reuses what the LLM has already read:** the KV cache is kept between turns, so only the new message is processed (prompt caching).

### Measurements so far

**LLM first token, before and after prompt caching.** Three scripted 16-turn conversations, 48 replies, temperature 0, with the LLM running alone:

| | Before | After |
|---|---|---|
| p50 | 891 ms | 53 ms |
| p95 | 1,387 ms | 582 ms |

Generation speed is about 85 tokens/s in both cases. Kokoro, also running alone, needs 169 ms (p50) and 297 ms (p95) per sentence over 60 sentences.

Measured on an M4 Pro with 24 GB, on battery power. Raw results are in [benchmarks/results](benchmarks/results). To repeat them:

```bash
uv run python benchmarks/latency.py llm --label prompt_cache
VOICEAGENT_PROMPT_CACHE=false uv run python benchmarks/latency.py llm --label no_cache
uv run python benchmarks/latency.py tts
```

The "before" column was recorded before old turns were dropped in groups. That change alone made no real difference (p50 907 ms); it is there so the cache stays usable.

**Speech recognition: why Parakeet replaced Whisper.** Word error rate (WER, lower is better) on the same audio:

| Audio | Whisper Small | Parakeet 0.6B v2 |
|---|---|---|
| Clean read speech | 3.5% | 2.0% |
| Kitchen noise, 0 dB SNR | 4.8% | 2.1% |
| Cafeteria noise, 10 dB SNR | 4.6% | 2.3% |
| Cafeteria noise, 0 dB SNR | 14.8% | 6.9% |
| Accented conversations | 25.5% | 17.3% |

| | Whisper Small | Parakeet 0.6B v2 |
|---|---|---|
| Time for clips up to 5 s, p50 / p95 | 126 / 152 ms | 45 / 72 ms |
| Peak memory | 1.5 GB | 3.5 GB |

Read speech: 320 LibriSpeech test-clean sentences from 40 speakers. Parakeet was trained on other LibriSpeech speakers, which favours it there. Conversations: 533 EdAcc clips from 15 speakers, too few per accent to compare accents. Measured on mains power.

Parakeet's weak point is that it also transcribes people talking in the background. In five minutes of cafeteria noise set 15 dB or more below the user, the loudness check cut false replies from between 5 and 16 to none. At 10 dB below, it did not help (7 with and without).

```bash
uv run python benchmarks/stt_accuracy.py whisper     # then: parakeet, compare
uv run python benchmarks/stt_accents.py whisper      # then: parakeet, compare
uv run python benchmarks/stt_false_turns.py
```

Test audio: [LibriSpeech](https://www.openslr.org/12) (CC BY 4.0), [DEMAND](https://zenodo.org/records/1227121) (CC BY 4.0) and [EdAcc](https://groups.inf.ed.ac.uk/edacc/) (CC BY-SA). It is not included in this repository.

**Full voice loop.** One live 11-turn session, recorded with Whisper and before prompt caching, so not a benchmark. Times start when the end of the user's turn is detected, 0.7 s after they stop talking. Whisper took 140 ms (median), and the first audio played after 1,057 ms (median) and 1,239 ms (worst). An end-to-end benchmark comes next.

**Current limitations**

- In a busy place, voices nearby that are almost as loud as the user can still trigger a reply.
- Half-duplex: while it thinks or speaks, it does not listen, and you cannot interrupt it yet. Use headphones.
- Occasional slow turn: after 12 remembered exchanges the oldest four are dropped, and the LLM must read the shortened history again (about 840 ms to the first token in the benchmark).
- The base model is weak at indirect references to earlier turns: after "What is the capital of Australia?", it could not answer "What city did I ask about?". Such cases will go into the evaluation set.
- No tools, no long-term memory, English only.

## Planned architecture

This is the target design. The voice pipeline above is built; the agent, tools, memory, interruption and web interface are not.

```mermaid
flowchart LR
  subgraph Browser["Web interface (React)"]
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

Listening, thinking and speaking work today. Approval of sensitive actions and interruption ("barge-in": if you start talking while it is speaking, it stops and listens) are planned.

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

Use headphones: the assistant does not listen while it speaks, but laptop speakers can
still leak into the microphone. macOS asks for microphone permission on the first run.

```bash
uv run voiceagent                          # speak, pause, hear the reply; Ctrl+C to stop
uv run python scripts/chat.py              # type instead of speaking
uv run python scripts/listen.py            # see what the voice activity detector hears
```

## Try the models

```bash
uv run pytest                                              # tests, with network access blocked for model tests
uv run python scripts/try_model.py tts "Hello there"       # text to speech
uv run python scripts/try_model.py stt                     # transcribe that audio
uv run python scripts/try_model.py tool "Save a note to call Sam"
```

## Tech stack

**In use:** Python 3.12, uv, asyncio, MLX (mlx-lm, mlx-whisper, mlx-audio), ONNX Runtime, sounddevice, pytest, Ruff, GitHub Actions.
**Planned:** QLoRA fine-tuning with MLX-LM, LangGraph, MCP, FastAPI, SQLite, Qdrant, MLflow, React, TypeScript.

## Privacy

All speech processing and inference are designed to run locally. The network is needed only to install dependencies and download models.
