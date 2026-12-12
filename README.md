# Real-Time Agentic Voice Assistant

A voice assistant that runs entirely on a MacBook: it listens, understands, uses tools and answers in natural speech, with **no paid APIs** and no data leaving the machine.

> **Status: early development.** The design is complete, the environment is set up and the pretrained models download locally. The assistant itself is not built yet, and no model has been fine-tuned. This README describes only what exists and what is planned.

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
| Basic voice conversation | ⬜ Planned |
| Latency benchmarks | ⬜ Planned |
| Tool calling | ⬜ Planned |
| Dataset pipeline | ⬜ Planned |
| Baseline evaluation, QLoRA fine-tuning, comparison | ⬜ Planned |
| MCP, memory and RAG, barge-in interruption | ⬜ Planned |
| Web interface | ⬜ Planned |

The full roadmap with acceptance criteria is in [PROJECT_PLAN.md](PROJECT_PLAN.md).

## Planned architecture

This is the target design. Today each model runs on its own; the connections between them are not built yet.

```mermaid
flowchart LR
  subgraph Browser["Web interface (React)"]
    Mic([Microphone])
    Spk([Speaker])
  end

  subgraph Mac["Backend: everything runs locally on the Mac"]
    VAD[Silero VAD<br/>is someone speaking?]
    STT[Whisper<br/>speech to text]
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

## Models

| Role | Model | Licence |
|---|---|---|
| Language model (to be fine-tuned) | Qwen3-4B-Instruct-2507, 4-bit | Apache-2.0 |
| Speech-to-text | Whisper Small (MLX) | Apache-2.0 (upstream) |
| Text-to-speech | Kokoro 82M | Apache-2.0 |
| Voice activity detection | Silero VAD | MIT |
| Embeddings | BGE-small-en-v1.5 | MIT |

Why these were chosen, with memory estimates and risks: [docs/FEASIBILITY.md](docs/FEASIBILITY.md).

## Setup

Requirements: Apple Silicon Mac, [Homebrew](https://brew.sh), about 5 GB of free disk for models and dependencies beyond the Python environment.

```bash
git clone https://github.com/AbuBakerAttique/real-time-agentic-voice-assistant.git
cd real-time-agentic-voice-assistant

brew install uv ffmpeg espeak-ng
uv sync                                    # Python 3.12 environment
uv run python scripts/download_models.py   # about 3-4 GB, one time only
```

Add `--with-comparison` to the download command to also fetch Qwen3.5-4B (about 3 GB), used to compare candidate models.

Developed on a MacBook Pro M4 Pro with 24 GB of memory.

## Try the models

```bash
uv run pytest                                              # tests, with network access blocked for model tests
uv run python scripts/try_model.py tts "Hello there"       # text to speech
uv run python scripts/try_model.py stt                     # transcribe that audio
uv run python scripts/try_model.py tool "Save a note to call Sam"
```

## Tech stack

**In use:** Python 3.12, uv, MLX.
**Planned:** MLX-LM (QLoRA), LangGraph, MCP, FastAPI, SQLite, Qdrant, MLflow, React, TypeScript.

## Privacy

All speech processing and inference are designed to run locally. The network is needed only to install dependencies and download models.
