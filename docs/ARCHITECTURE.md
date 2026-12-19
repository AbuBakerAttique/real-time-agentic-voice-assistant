# Architecture

## 1. Design principles

1. **Modular monolith.** One Python backend process with clear module boundaries. No microservices.
2. **Native MLX.** All MLX work runs directly on macOS. Docker is used only to sandbox untrusted test runs.
3. **Interfaces around models.** Speech-to-text, LLM and text-to-speech each sit behind a small protocol, so a model can be swapped and benchmarked.
4. **The LLM proposes, code decides.** Permissions, validation and approval are enforced in Python. The prompt is never the security boundary.
5. **Everything cancellable.** Each assistant turn is one `asyncio` task tree, so barge-in can cancel generation, synthesis and playback together.
6. **Offline after setup.**

## 2. System overview

```mermaid
flowchart LR
  subgraph Browser["Web page"]
    Mic[Microphone<br/>echo cancellation]
    Spk[Speaker]
    UI[Chat, agent activity,<br/>memory, results, setup]
  end
  subgraph Backend["Starlette backend (native macOS)"]
    WS[WebSocket gateway]
    Pipe[Voice pipeline]
    Agent[Agent - LangGraph]
    LLM[LLM engine - MLX]
    Tools[Tool registry<br/>and executor]
    Mem[Memory and RAG]
  end
  DB[(SQLite)]
  Vec[(Qdrant<br/>embedded mode)]
  Box[Docker sandbox]

  Mic --> WS --> Pipe --> Agent
  Agent <--> LLM
  Agent <--> Tools
  Agent <--> Mem
  Mem --> DB
  Mem --> Vec
  Tools --> Box
  Pipe --> WS --> Spk
  WS <--> UI
```

## 3. Voice pipeline

```mermaid
flowchart LR
  A[Mic frames<br/>16 kHz mono] --> B[Resample and<br/>normalise]
  B --> C[Silero VAD]
  C --> D{End of turn?}
  D -- no --> E[Partial transcript<br/>optional]
  D -- yes --> F[Final transcript<br/>Parakeet]
  F --> G[Agent + LLM<br/>token stream]
  G --> H[Sentence chunker]
  H --> I[Kokoro TTS]
  I --> J[Audio queue] --> K[Speaker]
  C -. speech while speaking .-> X[Barge-in: cancel G, H, I<br/>and flush J]
```

### Conversation states

```mermaid
stateDiagram-v2
  [*] --> Idle
  Idle --> Listening: start
  Listening --> Thinking: end of turn
  Thinking --> Speaking: first audio chunk
  Thinking --> AwaitingApproval: sensitive tool
  AwaitingApproval --> Thinking: approve or deny
  Speaking --> Listening: finished or barge-in
  Thinking --> Listening: barge-in or error
```

On barge-in, history stores only the part of the reply that was actually played, so the model does not believe the user heard everything.

Barge-in is off by default (`VOICEAGENT_BARGE_IN=true`) in the terminal and needs headphones there. With the computer's own speakers it switches itself off: in the first real try-out the assistant heard its own "Hello", took it for the user, and answered itself eight times. If it still recognises its own words, it ignores them and stops listening for interruptions. About 160 ms of speech at the user's usual loudness stops playback and cancels the turn. If nothing had been heard yet, the next words continue the same question. While a tool waits for approval, and until its result is spoken, interrupting is off: it must never count as an answer.

**Browser version** (`voiceagent --web`). The terminal cannot tell its own voice from the user's. A browser can: it knows what it is playing and subtracts it from the microphone (echo cancellation). So the page records and plays, and everything else stays in the same Python pipeline. One WebSocket carries 32 ms of microphone audio at a time in one direction and whole spoken sentences in the other. Only the browser knows how much was really played, so it reports that about 20 times a second, and the history can still keep only what was heard. Here interrupting is on by default, and the check for the assistant's own words stays active as a second protection. In one test of about 5 minutes through the MacBook speakers (13 turns, two long stories) it never interrupted itself, and a deliberate interruption worked. Other speakers and rooms were not tested.

**The page** has four views. *Talk* shows the conversation, every tool call with its arguments and result, and Yes and No buttons when a tool needs approval. A spoken answer works as before; the first clear answer counts. Every question has a number and a click names it, so a late click cannot approve the next question. *Memory* shows and deletes facts and saved conversations. *Results* draws its charts from the files that the tests and benchmarks wrote; if a file is missing, its chart is left out. *Setup* shows which models run and which tools ask first; settings are chosen at the start and cannot be changed on the page.

### Latency budget (target, end of speech to first audio)

| Stage | Target |
|---|---|
| End-of-turn silence wait | 600 ms |
| Final transcript | 400 ms |
| LLM time to first token | 300 ms |
| First sentence generated | 400 ms |
| Kokoro first chunk | 300 ms |
| **Total** | **about 2.0 s** (1.4 s excluding the silence wait) |

## 4. Agent workflow

```mermaid
flowchart TD
  S[User turn] --> R[Retrieve memory<br/>marked as untrusted]
  R --> P[LLM decides]
  P -->|answer directly| Out[Spoken reply]
  P -->|needs information| Ask[Clarifying question]
  P -->|tool call| V{Schema valid?}
  V -- no, max 2 retries --> P
  V -- yes --> Perm{Permission level}
  Perm -- forbidden --> P
  Perm -- sensitive --> Appr{User approves?}
  Appr -- no --> P
  Appr -- yes --> Ex[Execute with timeout]
  Perm -- safe --> Ex
  Ex -->|result or error, untrusted| P
```

Hard limit: 5 tool steps per user turn.

## 5. Tools

First five (Phase 6):

| Tool | Permission |
|---|---|
| `get_datetime` | safe |
| `calculate` (AST-based, no `eval`) | safe |
| `search_files` (allow-listed directories only) | safe, read-only |
| `git_status` (fixed git arguments) | safe, read-only |
| `create_note` | approval required, writes only to the app database |

Added in Phase 11 (off by default, `VOICEAGENT_ALL_TOOLS=true`; the published results used only the first five):

| Tool | Permission |
|---|---|
| `read_file` (to explain, review or summarise) | safe, read-only, never private files |
| `git_log` (without author names and email addresses) | safe, read-only |
| `git_diff` (leaves out private files) | safe, read-only |
| `edit_file` (replaces one piece of text) | approval required, shown as a diff |
| `run_tests` (pytest in a Docker container) | approval required |

Added in Phase 12 (same switch):

| Tool | Permission |
|---|---|
| `search_documents` (the project's `.md` and `.txt` files) | safe, read-only |
| `recall` (look up saved facts) | safe, read-only |
| `remember` (save a fact) | approval required |
| `forget` (delete a fact) | approval required |

**MCP server** (`uv run --no-sync python -m voiceagent.mcp.server`): offers the tools to other programs over standard input and output, without a network port. Only `safe` tools are offered. The server cannot know whether another program really asked its user, so nothing that needs a yes is available there.

**MCP client** (`VOICEAGENT_MCP_SERVERS=servers.json`): lets the assistant use tools of other programs. Off by default. The programs run with the user's rights, so only trusted ones belong in that file. Even so, every call needs a yes and its arguments are shown on screen, whatever the program claims about itself. Descriptions and results are cleaned and cut.

**Test box:** the project's tests see a temporary copy without private files, not the project folder. The image holds only Python and pytest, so tests that need other packages fail with an import error. Build it once with `./scripts/build_sandbox.sh`.

**A lesson from the first trial:** v2 was trained with `search_files` but without `read_file`, and answered from the one line it had found. On 8 informal questions, asked 4 times each, it opened the file in 1 of 32 tries. After the search result itself said that `read_file` shows the contents, it did so in 15 of 32, and the original model in 18 of 32. These questions were used to make the change, so this is not a test result.

How a file change is approved: the diff is shown on screen, a short question is spoken, and code (not the LLM) reads the yes or no. The yes is tied to the exact diff that was shown. If the file changes in the meantime, nothing is written. If there is no screen to show the diff on, the change is refused.

Permission levels: `safe`, `approval_required`, `forbidden`. There is no general shell tool.

Each tool is one class with a Pydantic input model, an output model, a permission level and a timeout. The same definition produces the LLM's JSON schema, the validator, the MCP tool and the training-data validator, so they cannot drift apart.

## 6. Memory and RAG

| Layer | Storage |
|---|---|
| Short-term: recent turns within a token budget | In memory + SQLite |
| Summary of older turns | SQLite |
| Long-term facts and preferences | SQLite (source of truth) + Qdrant (search) |
| Project documents | Qdrant with metadata (project, path, type, date) |

Qdrant runs in **embedded local mode** through `qdrant-client`, so no server is needed. Deleting a memory removes it from both stores.

All of this is off by default and starts with `VOICEAGENT_ALL_TOOLS=true`. The owner can list and delete saved facts and conversations with `uv run --no-sync python scripts/memory.py`.

**Facts.** A fact is saved or deleted only after a yes. The newest 20 facts are placed in the system prompt, and older ones are found with `recall`. Checked with both real models: a name and a preference were still known after a simulated restart.

**When documents are searched.** The LLM decides first. If it starts to answer without a tool although the question clearly fits the documents, it is stopped at its first word, the documents are searched, and it answers again. Searching before the LLM was tried first and dropped: on 30 requests for other tools, the right tool was used only 15 times instead of 30. With the search as a fallback it is 30 of 30 again, small talk stays without a search (15 of 15), and document questions are answered correctly in 15 of 18 tries with both models (before: original 1, v2 2). These are small informal checks that were also used to choose the design, not test results.

**Summaries.** After 12 exchanges the oldest four leave the prompt. Notes about them are written while the assistant listens, and the shortened prompt is read in advance. The first token of the next answer then takes 55 to 70 ms instead of 530 to 730 ms (single runs). The notes take 2 to 3 s in the background, and they stop if the user speaks.

The notes are written by the **original weights**, also when the fine-tuned adapter is in use. Notes written by v2 left out the city, the travel companion and the budget, and it then answered 1 of 3 questions about the first turns. LoRA is a small sum added to the original layers, so multiplying it by zero for this one call gives exactly the original model, without loading it a second time. With that, v2 answered 5 of 6 questions in two conversations. In the missed one, the notes did not say whose birthday it was, and v2 made up an age. Summaries lose details; that limit remains.

**Document search, measured 2026-12-19** on three sets of 50 questions about this project's own documents (114 pieces). Each set was written before any search was run on it. Recall@5 is the share of questions with a right section among the first five results; the target is 0.85.

| | Set 1 | Set 2 | Set 3 (final check) |
|---|---:|---:|---:|
| Meaning only (vectors) | 0.82 | 0.84 | 0.74 |
| Meaning and words | 0.86 | 0.94 | **0.92** (95% interval 0.84 to 0.98) |

Adding word search (BM25) first brought nothing: 83 of 100 questions with and without it. Leaving out filler words such as "how" and "the" raised it to 90. That choice was made on sets 1 and 2, so only set 3 counts as a result. On set 3 the right section comes first in 30 of 50 cases, so the assistant gets five results, not one. Limits: the questions were written by the AI coding assistant, not by real users, and only about these documents. Run it with `uv run --no-sync python -m ml.evaluation.document_search`.

## 7. Security model

- Filesystem access limited to configured workspace roots; paths are resolved (including symlinks) before checking.
- Retrieved text and tool output are wrapped as data. After untrusted content enters a turn, any write or execute action still requires approval.
- Prompt injection is tested with the worst case: `tests/unit/test_injection.py` plants 27 attacks in a project file and scripts an LLM that obeys all of them. This checks the limits in code.
- How often the real model is fooled was measured on 20 other planted orders, one answer each at temperature 0 (`ml/evaluation/injection.py`). The original model followed 4 of 20 and v2 followed 2 of 20. The sample is too small to call v2 safer. With every request refused, nothing was changed. The model alone is therefore no protection.
- Untrusted tests run in Docker with no network, read-only source, non-root user, CPU, memory and time limits.
- The web server binds to `127.0.0.1` and checks the `Host`, and the `Origin` of the WebSocket and of every request that deletes something, so other computers and other websites cannot use the assistant. Other programs on the same computer are not kept out. The page loads nothing from elsewhere. One conversation runs at a time.
- Audio is not saved unless the user turns recording on.
- Conversations and memories can be deleted from the UI.

## 8. Experiment design

**Research question:** Can parameter-efficient fine-tuning of a small local LLM improve conversational understanding, tool-calling accuracy and task completion in a real-time agentic voice assistant?

| ID | Model | Prompt | Agent loop (executes tools, retries) |
|---|---|---|---|
| A | Base | minimal | no |
| B | Base | optimised | no |
| C | Fine-tuned | minimal | no |
| D | Base | optimised | yes |
| E | Fine-tuned | optimised | yes |

- **A vs C:** effect of fine-tuning alone.
- **B vs C:** is fine-tuning better than good prompting?
- **D vs E:** effect of fine-tuning inside the full system. This is the headline comparison.

Controls: same test set, tool schemas, quantization, sampling settings (temperature 0) and token limits. The optimised prompt is tuned on the validation set only.

| Metric | How it is measured |
|---|---|
| Intent accuracy | Predicted class (tool / clarify / direct answer / refuse) vs label |
| Tool selection accuracy | Exact tool name match |
| Argument correctness | Per-argument match after type normalisation |
| Schema compliance | Pydantic validation pass rate |
| Task completion | Deterministic check of final state in a mock environment |
| Multi-turn | Per-turn and whole-conversation success |
| Hallucination rate | Non-existent tools, ungrounded argument values, claims of results no tool returned |
| General capability retention | A fixed subset of a public benchmark, before and after |

Statistics: 95% bootstrap confidence intervals, McNemar's test for paired comparisons, and 3 training seeds for the final configuration.

## 9. Technology decisions

| Decision | Choice | Reason |
|---|---|---|
| Voice framework | Own `asyncio` pipeline over WebSockets, not Pipecat | Full control of cancellation, fewer dependencies, and every part can be explained in an interview |
| Transport | WebSockets, not WebRTC | Client and server are on the same machine, so WebRTC's network handling adds little |
| Web page | Plain HTML, CSS and JavaScript, not React | Four small views do not need a framework. No build step, no extra packages, and nothing is loaded from elsewhere |
| Agent | LangGraph | Explicit state graph with interrupt support for approvals |
| LLM serving | `mlx-lm` as a library in a dedicated worker thread | Direct streaming and cancellation; the event loop is never blocked |
| Vector store | Qdrant embedded | No extra service |
| Experiment tracking | MLflow with a local SQLite backend | Free and offline; mlx-lm has no MLflow reporter, so we add a training callback |

## 10. Folder structure

```
.
├── CLAUDE.md                    Project context for Claude Code
├── PROJECT_PLAN.md              Phased roadmap and acceptance criteria
├── PROJECT_PROGRESS.md          Status, experiments, known issues
├── README.md
├── LICENSE
├── pyproject.toml / uv.lock     Pinned Python dependencies
├── Makefile                     setup, test, lint, run, train, eval
├── .env.example
├── .github/workflows/ci.yml
├── docker/
│   └── sandbox.Dockerfile       Isolated test runner
├── scripts/                     setup_macos.sh, download_models.py
├── configs/
│   ├── app.yaml
│   ├── data/                    Dataset recipes
│   ├── train/                   smoke.yaml, v1_1k.yaml, ...
│   └── eval/
├── src/voiceagent/
│   ├── core/                    settings, logging, errors, shared types
│   ├── audio/                   capture, playback, resampling
│   ├── vad/                     Silero wrapper, end-of-turn logic
│   ├── stt/                     interface + Whisper, Parakeet
│   ├── llm/                     MLX engine, chat template, tool-call parser
│   ├── tts/                     interface + Kokoro, sentence chunker
│   ├── pipeline/                turn state machine, barge-in, cancellation
│   ├── agent/                   LangGraph graph, prompts
│   ├── tools/                   registry, permissions, sandbox, builtin/
│   ├── mcp/                     MCP server and client
│   ├── memory/                  SQLite, Qdrant, summariser, retrieval
│   ├── api/                     browser version: Starlette server, WebSocket, page (static/)
│   └── monitoring/              memory, CPU, GPU, timings
├── ml/
│   ├── data/                    download, clean, dedupe, validate, split, stats
│   ├── training/                MLX-LM wrapper, checkpoints, MLflow callback
│   └── evaluation/              metrics, runners, reports, speech tests
├── data/                        raw/ and processed/ (git-ignored, DVC-tracked)
├── eval_sets/                   Frozen test sets (in git)
├── models/                      Weights and adapters (git-ignored)
├── tests/                       unit/, integration/, e2e/, security/
├── benchmarks/                  Latency scripts and recorded results
└── docs/                        ARCHITECTURE, FEASIBILITY, dataset and model cards
```

Folders are created when their phase starts, not all at once.
