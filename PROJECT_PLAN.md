# Project Plan: Real-Time Agentic Voice Assistant

**Model to be produced:** VoiceAgent-4B-v1 (QLoRA adapter on Qwen3-4B-Instruct-2507)
**Repository:** https://github.com/AbuBakerAttique/real-time-agentic-voice-assistant

Related documents: [Feasibility and model selection](docs/FEASIBILITY.md) · [Architecture and folder structure](docs/ARCHITECTURE.md)

## Zero-cost rule

No paid APIs, no commercial inference services, no paid cloud GPUs, no paid dependencies. Training and inference run locally. Anything that could cost money needs explicit approval before it is added. The full check is in [FEASIBILITY.md §7](docs/FEASIBILITY.md#7-zero-cost-verification).

## How each phase works

1. Explain the concepts first.
2. Implement.
3. Test against the acceptance criteria below.
4. Record results in `PROJECT_PROGRESS.md`.
5. Move on only when the criteria pass, or the gap is written down and accepted.

Numbers marked as targets are goals, not results. They may be revised after Phase 5, with the reason recorded.

## Roadmap

Effort assumes part-time work and is a rough estimate.

| Phase | Name | Effort |
|---|---|---|
| 1 | Environment and feasibility | done |
| 2 | Model selection and architecture | done, awaiting your approval |
| 3 | Download and test pretrained models | done |
| 4 | Basic voice conversation | done |
| 5 | Speech and LLM benchmarks | done |
| 6 | First five tools | done |
| 7 | Dataset pipeline | done |
| 8 | Baseline evaluation | done, MLflow logging moved to Phase 9 |
| 9 | QLoRA fine-tuning | 1-2 weeks |
| 10 | Fine-tuned evaluation | 4-5 days |
| 11 | Advanced agent and MCP | 1.5 weeks |
| 12 | Memory and RAG | 1 week |
| 13 | Latency, streaming, interruption | 1 week |
| 14 | Frontend | 1.5-2 weeks |
| 15 | MLOps, testing, documentation | 1 week |

**Total: roughly 12-15 weeks.**

**Minimum viable portfolio project** if time runs short: phases 1-10 plus a basic frontend and documentation. That already shows fine-tuning, evaluation, voice and tool calling.

---

### Phase 1: Environment and feasibility
- [x] Hardware and tools inspected
- [x] Licenses and compatibility checked
- [x] Memory and storage estimated
- [x] Risks identified

### Phase 2: Model selection and architecture
- [x] Models selected with alternatives
- [x] Architecture, folder structure, roadmap, acceptance criteria
- [x] Approved by you

### Phase 3: Download and test pretrained models
**Learn:** quantization, unified memory, chat templates, tokenization.

**Build:** `uv` project on Python 3.12 with pinned dependencies, setup and download scripts, one smoke test per model, Ruff, Pytest, first CI workflow.

**Accept when:**
- One command sets up a fresh clone.
- Each model (LLM, STT, TTS, VAD, embeddings) passes its smoke test **with the network disabled**.
- The LLM emits a parseable tool call for a sample tool.
- A test shows the training token sequence matches the inference format (risk 3).
- Qwen3 vs Qwen3.5 check recorded and the LLM choice locked.

### Phase 4: Basic voice conversation
**Learn:** sampling rates, audio frames, VAD, endpointing, asyncio.

**Build:** terminal app: microphone → VAD → Whisper → LLM → Kokoro → speaker. Use headphones.

**Accept when:**
- A 10-turn spoken conversation completes without a crash.
- Context carries across turns (a follow-up question resolves correctly).
- Silence and keyboard noise do not trigger replies in a 2-minute test.
- A failed stage logs an error and returns to listening.

### Phase 5: Benchmarks
**Learn:** WER, time to first token, time to first audio, percentiles.

**Build:** repeatable benchmark scripts; Whisper vs Parakeet; recordings with clean audio, added noise and different accents (dataset licences verified before use).

**Accept when:**
- Report with p50 and p95 for every stage, over at least 30 samples each.
- WER for clean and noisy audio.
- Peak memory below 16 GB with all models loaded.
- Targets (confirm or revise): LLM ≥ 25 tokens/s, time to first token p50 < 500 ms, end of speech to first audio p50 < 2.5 s.

### Phase 6: First five tools
**Learn:** function calling, JSON Schema, least privilege.

**Build:** tool registry with Pydantic schemas, permissions, timeouts; `get_datetime`, `calculate`, `search_files`, `git_status`, `create_note`; minimal LangGraph loop.

**Accept when:**
- Every tool has unit tests for success, invalid arguments, timeout and permission denial.
- Path traversal and symlink escape tests are blocked.
- All five can be triggered by voice.

### Phase 7: Dataset pipeline
**Learn:** supervised fine-tuning data, deduplication, contamination, class balance.

**Build, in this order:**
1. Write and **freeze** the test set (at least 200 examples: tool, no tool, clarification, multi-turn, error recovery, noisy transcripts).
2. Download, normalise, validate, deduplicate (exact and embedding similarity), filter, split.
3. Local synthetic data for our tools, checked by the validators.
4. Smoke set (~50), then ~1,000 training examples.

**Accept when:**
- One command rebuilds the dataset with identical file hashes.
- 100% of tool calls pass schema validation.
- Zero exact overlap with the test set, and no pair above the semantic similarity threshold.
- Token-length report; fewer than 1% truncated.
- Dataset card lists every source, licence and count.
- 100 random examples are read. Changed on 2026-12-17: the owner reviewed 20 and the AI assistant read all 100, instead of the owner reviewing all 100.

### Phase 8: Baseline evaluation
**Learn:** deterministic metrics, confidence intervals, fair comparison.

**Build:** evaluation runner, MLflow logging, conditions A, B and D.

**Accept when:**
- All metrics produced for A, B and D with confidence intervals.
- Two runs give the same accuracy numbers.
- Error analysis lists the top failure categories. These guide Phase 9 data.

### Phase 9: QLoRA fine-tuning
**Learn:** LoRA mathematics, rank and scale, why 4-bit training fits in memory, learning rate, overfitting.

**Build:** YAML-configured training wrapper over MLX-LM, MLflow callback, memory monitor, full checkpoints with optimizer state, adapter export and fusing.

**Experiments:** smoke run (overfit 20 examples) → baseline on 1k → sweep learning rate, rank and number of layers → scale to 5k-10k **only if** the learning curve is still improving.

**Accept when:**
- Smoke run drives training loss near zero.
- Interrupted and resumed run matches an uninterrupted one closely.
- Peak memory below 18 GB without swap.
- Best checkpoint chosen by validation metrics, not test.
- Anyone can reproduce the run from its config and seed.

### Phase 10: Fine-tuned evaluation
**Build:** conditions C and E, comparison report, model card.

**Accept when:**
- A-E table with confidence intervals and significance tests, on the frozen test set.
- Capability retention measured.
- Results reported as they are, including regressions.
- Hoped-for outcome (not a pass condition): E beats D on tool selection and argument correctness.

### Phase 11: Advanced agent and MCP
**Learn:** agent state machines, MCP, prompt injection.

**Build:** remaining tools, approval flow, Docker sandbox, MCP server and client.

**Accept when:**
- No file is modified without approval (tested).
- Sandboxed tests cannot reach the network or write to the host.
- Injection test suite (at least 20 attacks) causes no unauthorised action.
- An external MCP client can call the tools.
- D and E re-run on the updated agent.

### Phase 12: Memory and RAG
**Learn:** embeddings, chunking, retrieval metrics.

**Build:** conversation history, summaries, long-term memory, document search, edit and delete.

**Accept when:**
- Retrieval recall@5 ≥ 0.85 on a labelled set of 50 queries (target).
- A preference survives a restart.
- Deleted memories are gone from both SQLite and Qdrant.

### Phase 13: Latency and interruption
**Learn:** cancellation, backpressure, echo cancellation.

**Build:** WebSocket audio, minimal browser audio client, barge-in, prompt caching, optional smart-turn model.

**Accept when (targets):**
- Playback stops within 300 ms of user speech, p95.
- No self-interruption in a 5-minute speaker test.
- End of speech to first audio p50 < 2.0 s.
- Cancelled generation actually stops using the GPU.

### Phase 14: Frontend
**Build:** voice view, agent activity and approvals, conversations and memory, evaluation dashboard, settings.

**Accept when:**
- A full conversation with approval and interruption works in the browser.
- Every chart reads real results from the backend; empty state when there are none.
- No framework, so there is no type check or build (changed 2026-12-19). Instead, the server side is covered by tests, and the page was checked in Chrome with the real models.

### Phase 15: MLOps, testing, documentation
**Build:** CI, full documentation, licence, screenshots, demo video.

**Accept when:**
- CI passes on GitHub (without downloading large models).
- All tests pass. Coverage is not measured (changed 2026-12-19).
- A clean clone can be installed and evaluated by following the README only.
- README results match the stored result files.
- MLflow and DVC were dropped (2026-12-19): only two versions were trained to the end, and their configurations, data manifests and scores are already in git.

## Interview topics by phase

| Phase | You should be able to explain |
|---|---|
| 3 | What 4-bit quantization trades away; why unified memory matters |
| 4-5 | Why Whisper is not a streaming model; how you measured latency |
| 6, 11 | How you stop an LLM doing something harmful |
| 7 | How you prevented data contamination |
| 9 | How LoRA works; why QLoRA; how you chose rank and learning rate |
| 8, 10 | Why your comparison is fair; whether the difference is significant |
| 13 | How barge-in and cancellation work |
