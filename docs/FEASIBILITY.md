# Feasibility Assessment

Checked on 2026-12-11. Licenses and versions come from the Hugging Face and PyPI APIs unless noted. Memory, speed and latency figures are **estimates** until Phase 5 measures them.

**Verdict: feasible on this machine with no paid services.**

## 1. Development machine

| Item | Value |
|---|---|
| Chip | Apple M4 Pro, 12 CPU cores (8 performance + 4 efficiency), 16 GPU cores, Metal 4 |
| Unified memory | 24 GB |
| Free disk | 206 GB of 460 GB |
| OS | macOS 27.2.1, arm64 |

### Tools

| Tool | Status | Action |
|---|---|---|
| Python | 3.11, 3.12, 3.13, 3.14 installed | Use **3.12**: `misaki` (Kokoro's text-to-phoneme library) requires < 3.13 |
| uv 0.13.9 | Installed | Environment and lockfile manager |
| Node 22, npm | Installed | Frontend |
| git, gh | Installed | |
| Docker 29.7.2 | Installed, daemon not running | Needed only for the test sandbox (Phase 6) |
| ffmpeg | Missing | `brew install ffmpeg` (Phase 3) |
| espeak-ng | Missing | `brew install espeak-ng` if Kokoro needs the fallback phonemizer (Phase 3) |
| Xcode | Command Line Tools only | Sufficient |

Ollama already has `qwen3:4b-instruct` and `nomic-embed-text`. The project does not use them, because fine-tuning and inference run through MLX.

## 2. Model selection

### Conversational LLM (the only model we fine-tune)

| Candidate | License | 4-bit size | Assessment |
|---|---|---|---|
| **Qwen3-4B-Instruct-2507** | Apache-2.0 | 2.28 GB | **Selected.** Plain dense transformer, mature mlx-lm LoRA path, native tool-call template, non-thinking (lower voice latency) |
| Qwen3.5-4B | Apache-2.0 | 3.06 GB | Newer, but has open MLX training issues: [slow backward pass](https://github.com/ml-explore/mlx-lm/issues/1956), [Metal resource crash](https://github.com/ml-explore/mlx-lm/issues/1185), [merged-adapter mismatch](https://github.com/ml-explore/mlx-lm/issues/1058). Optional comparison later |
| Gemma 4 E4B | Apache-2.0 upstream; the MLX 4-bit repo is tagged `gemma` | 5.18 GB | More than twice the memory; license tag inconsistency |
| Ministral 3 3B | Apache-2.0 | not checked | Possible fallback |
| Granite 4.0 Micro | Apache-2.0 | not checked | Possible fallback |

MLX build used: `mlx-community/Qwen3-4B-Instruct-2507-4bit`.

### Selection check (2026-12-12): Qwen3 locked

24 hand-written requests with 5 tools, temperature 0, one run on the M4 Pro. Script: `benchmarks/compare_llms.py`; raw output: `benchmarks/results/`.

| Measure | Qwen3-4B | Qwen3.5-4B (thinking off) |
|---|---|---|
| Correct tool choice and arguments | 24/24 | 23/24 |
| Median time to first token, with tool schemas | 0.95 s | 1.25 s |
| Median generation speed | 59 tokens/s | 52 tokens/s |
| Peak MLX memory | 3.0 GB | 3.4 GB |

Limits of this check:

- The sample is small and easy. A one-case difference in accuracy means nothing, and a perfect score shows the check cannot reveal Qwen3's weaknesses.
- The decision rests on speed, memory and the reported Qwen3.5 training issues (from GitHub reports, not reproduced here).
- Time to first token is above the 0.5 s target, probably because the tool schemas are re-processed on every request. Prompt caching should be tested.
- The evaluation set in Phase 7 must be much harder than this.

### Other models (used as-is)

| Component | Selected | License | Size | Benchmark alternative |
|---|---|---|---|---|
| Speech-to-text | `mlx-community/parakeet-tdt-0.6b-v2` (since 2026-12-15) | CC-BY-4.0 | 2.5 GB | Whisper Small (`mlx-community/whisper-small-mlx`, 0.48 GB, Apache-2.0 upstream, the MLX repo has no license tag): the first choice, replaced after the benchmark showed more errors and slower transcription |
| Text-to-speech | `mlx-community/Kokoro-82M-bf16` | Apache-2.0 | 0.39 GB | None needed initially |
| Voice activity detection | Silero VAD (ONNX) | MIT | < 0.01 GB | |
| End-of-turn (Phase 13, optional) | `pipecat-ai/smart-turn-v3` | BSD-2-Clause | 0.09 GB | Silence timeout |
| Embeddings | `BAAI/bge-small-en-v1.5` via `fastembed` | MIT / Apache-2.0 | ~0.1-0.4 GB | Nomic Embed v1.5 (Apache-2.0, larger) |

### Streaming support: what is real

| Stage | Reality | What we will claim |
|---|---|---|
| VAD | True frame-by-frame | Streaming |
| Whisper | **Not streaming.** It decodes fixed windows | Partial transcripts come from re-decoding a growing buffer, labelled "pseudo-streaming" |
| LLM | True token streaming | Streaming |
| Kokoro | Generates one text segment at a time | "Sentence-chunked synthesis" |
| Playback | Chunked | Streaming |

## 3. Datasets

| Dataset | License | Use |
|---|---|---|
| Custom examples for our own tools | Ours | Training and test. The most important source |
| `Salesforce/xlam-function-calling-60k` | CC-BY-4.0, gated (free Hugging Face account, accept terms) | Training: tool calls |
| `NousResearch/hermes-function-calling-v1` | Apache-2.0 | Not used in v1: requests are far too long for speech |
| `Team-ACE/ToolACE` | Apache-2.0 | Training: tool calls, multi-turn |
| `glaiveai/glaive-function-calling-v2` | Apache-2.0 | Training, only after heavy filtering (older, needs parsing) |
| `nvidia/When2Call` | CC-BY-4.0 | Asking for clarification and refusing. Its training part contains no tool calls |
| `HuggingFaceTB/everyday-conversations-llama3.1-2k` | Apache-2.0, but generated with Llama 3.1 | **Excluded** (the Llama licence requires "Llama" at the beginning of the name of a distributed model trained on its output) |
| `ise-uiuc/Magicoder-OSS-Instruct-75K` | MIT | Training: small software-engineering share |
| `gorilla-llm/Berkeley-Function-Calling-Leaderboard` | Apache-2.0 | **Evaluation only, never trained on** |
| `Salesforce/APIGen-MT-5k` | CC-BY-**NC**-4.0 | **Excluded** (non-commercial) |

## 4. Memory estimate

### Running the assistant

| Component | Estimate |
|---|---|
| macOS, browser, editor | 6-8 GB |
| LLM weights (4-bit) | 2.3 GB |
| KV cache and generation buffers (8k context) | 0.5-1 GB |
| Whisper Small | 0.6-1 GB |
| Kokoro | 0.5-1 GB |
| Embeddings, VAD, vector store | 0.5 GB |
| Python backend and frontend dev server | 1 GB |
| **Total** | **about 12-15 GB of 24 GB** |

### Fine-tuning (assistant stopped)

QLoRA on the 4-bit model with batch 4, sequence length 2048, 16 LoRA layers: about **7-12 GB** peak. If it swaps, in order: enable gradient checkpointing, batch 2 with 2 accumulation steps, sequence length 1536, 8 LoRA layers.

Training and the live assistant are not run at the same time.

## 5. Storage estimate

| Item | Estimate |
|---|---|
| Models (selected + comparison candidates + full-precision base) | 15-20 GB |
| Datasets, raw and processed | 2-3 GB |
| Python environment, node_modules | 5 GB |
| Adapters, checkpoints, fused models, MLflow | 5-10 GB |
| Docker images | 2-3 GB |
| **Total** | **about 30-40 GB** (206 GB free) |

## 6. Technical risks

| # | Risk | Impact | Mitigation |
|---|---|---|---|
| 1 | Fine-tuning does not beat the prompted base model (Qwen3 already calls tools well) | Weak headline result | Focus data on measured baseline failures; our tool set; spoken-style and noisy-transcript input. A null result is reported honestly |
| 2 | Evaluation contamination or a too-easy test set | Invalid conclusions | Write and freeze the test set **before** building training data; exact + semantic dedup against it; hold out whole tools to test generalisation |
| 3 | Chat-template mismatch: the Qwen3 MLX template appears to add an empty `<think></think>` block to the final assistant turn but not to the generation prompt | Model trains on a format it never sees at inference | Phase 3 token-level test; ship a corrected template used by both training and inference |
| 4 | `mlx_lm` with `--mask-prompt` trains only on the **last** message | Earlier turns of multi-turn data are never learned | Expand each conversation into one example per assistant turn |
| 5 | `--resume-adapter-file` restores weights only, not optimizer state | "Resumed" runs differ from uninterrupted ones | Our training wrapper also checkpoints optimizer state and step |
| 6 | Barge-in: the microphone hears the assistant's own voice | Assistant interrupts itself | Browser echo cancellation (`getUserMedia`); headphones for the Phase 4 command-line version |
| 7 | End-to-end latency feels slow | Poor demo | Latency budget per stage, prompt caching for tool schemas, sentence-level TTS |
| 8 | Whisper errors corrupt tool arguments (file names, code identifiers) | Wrong tool calls | Noisy-transcript training data; fuzzy file matching; confirmation before sensitive actions |
| 9 | Prompt injection from files, commit messages or documents | Unauthorised actions | Permissions enforced in code, not by the prompt; approval gate; injection test suite |
| 10 | Running tests from an untrusted repository executes arbitrary code | Machine compromise | Docker sandbox: no network, read-only mount, CPU, memory and time limits |
| 11 | Scope is very large for one person | Unfinished project | Phases with exit criteria; a minimum viable project is defined in the plan |

## 7. Zero-cost verification

| Item | Cost | Note |
|---|---|---|
| All models, datasets, libraries | Free | Open weights and open source |
| Hugging Face account | Free | Needed once for the gated xLAM dataset |
| GitHub and GitHub Actions | Free | Actions is free for **public** repositories |
| Docker Desktop | Free for personal and educational use | Commercial use in larger companies needs a licence; Colima is a free alternative |
| MLflow, DVC, Qdrant | Free, run locally | No hosted tiers |

Things to switch off or avoid:

- LangGraph pulls in the LangSmith client. Set `LANGSMITH_TRACING=false`; never add a LangSmith key.
- Disable telemetry: `HF_HUB_DISABLE_TELEMETRY=1`, `MLFLOW_DISABLE_TELEMETRY=true`.
- After downloads, run with `HF_HUB_OFFLINE=1`.
- Pipecat's core package depends on the `openai` client library. This is one reason we write our own pipeline.
- `mlx-embeddings` is GPL-3.0, so we use `fastembed`. Kokoro's English fallback phonemizer (`phonemizer-fork`, espeak-ng) is also GPL-3.0: keep it an optional, separately installed dependency and document it.
