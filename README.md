<div align="center">
  <img src="src/ui/assets/favicon.svg" width="68" height="68" alt="">
  <h1>Chronicle</h1>
  <p><strong>A local AI assistant with persistent memory and document citations.</strong><br>
  Keep useful facts across chats, ask questions about your files and verify answers against their sources.</p>
  <p>
    <a href="#quick-start"><img src="docs/assets/badges/python.svg" alt="Python 3.13"></a>
    <a href="docs/guides/backend.md"><img src="docs/assets/badges/django.svg" alt="Django API"></a>
    <a href="src/ui/chat.py"><img src="docs/assets/badges/chainlit.svg" alt="Chainlit Chat"></a>
    <a href="src/retrieval/retriever.py"><img src="docs/assets/badges/langchain.svg" alt="LangChain Retrieval"></a>
    <a href="docs/research/memgpt.md#which-id-belongs-to-what"><img src="docs/assets/badges/sqlite.svg" alt="SQLite memory"></a>
    <br>
    <a href="https://ollama.com/library/hermes3:8b"><img src="docs/assets/badges/ollama.svg" alt="Ollama · Hermes 3 8B"></a>
    <a href="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"><img src="docs/assets/badges/minilm.svg" alt="Embeddings · all-MiniLM-L6-v2"></a>
    <a href="docs/guides/documents.md#index-and-recovery"><img src="docs/assets/badges/chroma.svg" alt="ChromaDB Local"></a>
  </p>
  <p>
    <a href="#demo-video">Demo</a> ·
    <a href="#product-tour">Product tour</a> ·
    <a href="#quick-start">Quick start</a> ·
    <a href="#architecture">Architecture</a> ·
    <a href="docs/research/memgpt.md">MemGPT</a> ·
    <a href="#safety-and-recovery">Safety</a> ·
    <a href="#evaluation">Evaluation</a> ·
    <a href="docs/README.md">Documentation</a>
  </p>
</div>

## ❌ The Problem

A model can only read what fits in its current context. An earlier promise, an updated file or a preference from yesterday may be missing. Pasting the entire conversation back into each prompt costs tokens and still leaves the reader guessing which source supports the answer.

## ✅ The Solution

Chronicle adapts [MemGPT](https://arxiv.org/abs/2310.08560) with a **three-tier memory architecture**. A new chat can remember your name while keeping the previous chat’s messages and files separate.

| Memory layer | Current storage | Purpose |
| --- | --- | --- |
| **Core memory** | SQLite · `profile` and `working` | Keep your name, preferences and persona available across chats when memory is enabled. |
| **Recall memory** | SQLite · `turns`, `events`, `rolling` | Resume a conversation and search earlier exchanges in the same thread. |
| **Archival memory** | SQLite · `archive_notes` and `documents` · ChromaDB vector index | Retrieve related notes and passages, then check answers against the cited file version. |

[SQLite](src/core/session.py) stores the profile, conversations and original files in `CHRONICLE_HOME/chronicle.sqlite3`. ChromaDB holds a rebuildable search index.

**Need the original wording?** Ask `Quote my saved preferences.` Chronicle reads that field directly when memory is enabled. [How exact recall works](docs/guides/memory.md#read-a-saved-value-exactly)

### 🧠 Major research concepts

- **Self-editing memory** lets the model request a profile change or save a note through a function call. Each kind of write needs permission.
- **Virtual context management** keeps recent turns in view, summarizes older ones and retrieves details when needed. The model’s native window stays fixed.
- **Interrupts and control flow** let events trigger a model step. Tool results can continue a turn. The Python controller supports an explicit heartbeat and yield.

**Document search** uses MiniLM and ChromaDB to find up to 20 candidates per pool. Within the first pool, exact phrases and common skills headings can qualify a passage even when its similarity score is low. A local [cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) scores the query with each qualifying passage. Document searches return up to five per page, subject to the context budget. [Ranking and pagination](docs/guides/documents.md#local-reranking)

[All six concepts and the paper](docs/research/memgpt.md#major-research-concepts) · [How records are scoped](docs/research/memgpt.md#which-id-belongs-to-what) · [Memory study](docs/evaluation/protocol.md#delayed-recall-and-conversation-openers)

## Demo video

**Plan a stargazing night with Chronicle.** Watch Mira divide visitors among telescopes, write a Python function and check the weather plan against the club notice. **Unmute for narration.**

https://github.com/user-attachments/assets/0a35bd85-d803-44bf-82a1-7c188f5dc5a9

[Download the MP4](docs/assets/demo/Chronicle-demo.mp4) · [Follow along](docs/guides/walkthrough.md) · Play offline with `python app.py videos`

## Product tour

| Remember a name across chats | Choose what the model can change |
| --- | --- |
| [![A new conversation recalls Mira Patel](docs/assets/screenshots/remembered.png)](docs/assets/screenshots/remembered.png) | [![Python Coder settings with separate profile and archive write permissions](docs/assets/screenshots/permissions.png)](docs/assets/screenshots/permissions.png) |
| Say `Call me Mira Patel.` Start a new chat and ask for your name. | Open **Settings** to choose a mode. Model edits to memory require separate permission. |
| **Turn a calculation into Python** | **Attach a document** |
| [![Python function dividing visitors among telescopes](docs/assets/screenshots/python.png)](docs/assets/screenshots/python.png) | [![A club notice and question ready to send](docs/assets/screenshots/meet-written.png)](docs/assets/screenshots/meet-written.png) |
| Try `Calculate 24 / 6`. Switch to **Python Coder** for a reusable function. Generated code stays on screen. | Attach the [club notice](samples/stargazing-night.txt) and ask `When and where does the stargazing group meet?` |
| **Export the plan** | **Check a missing fact** |
| [![PDF report available in the chat](docs/assets/screenshots/export.png)](docs/assets/screenshots/export.png) | [![Parking price is absent from the file, with one search and zero model calls](docs/assets/screenshots/no-price.png)](docs/assets/screenshots/no-price.png) |
| Ask what happens if it’s cloudy. Use `/pdf last` to save the answer for volunteers. | Ask `From my files, how much does parking cost?` The notice gives no price. Chronicle stops after one search. |

**Check the citation.** Open **Source 1** to compare the meeting place and time with the original notice.

[![Chronicle shows the cited meeting time alongside the original stargazing notice](docs/assets/screenshots/check-source.png)](docs/assets/screenshots/check-source.png)

[Try the prompts](docs/guides/walkthrough.md#follow-along) · [Replace a file](samples/README.md#project-aurora) · [Chat controls](docs/guides/operations.md#chat-controls)

## Quick start

**Already installed?** Open [app.py](app.py) in VS Code and click **Run Python File**. Chronicle opens chat directly in your default browser. The first launch creates a private local workspace automatically. Later launches reopen your conversations. No registration or password is required. Keep the terminal open while chatting and press `Ctrl+C` to stop.

**New computer** · Install **Python 3.13** and start [Ollama](https://ollama.com/) locally. Run these commands in PowerShell from the folder containing `app.py` to install packages and download the models.

```powershell
py -3.13 -m venv .venv-local
$py = Join-Path $PWD '.venv-local\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -m pip check
$env:CHRONICLE_ONLINE = '0'
ollama pull hermes3:8b
& $py app.py prepare
& $py app.py
```

`prepare` caches the embedding model and cross-encoder. Retrieval runs locally. Set `CHRONICLE_RERANK=0` before setup and launch to use cosine search alone.

Try `Calculate 24 / 6` → **4.0**. Open chat through the launcher each time. The browser receives a single-use link for this session. Anyone who can run Chronicle under your OS account can open your workspace. [Launcher commands](docs/guides/operations.md#launcher-commands)

[Command line](docs/guides/operations.md#command-line) · [API only](docs/guides/backend.md#access) · [Configuration](.env.example) · [Troubleshooting](docs/guides/operations.md#if-a-step-fails)

### CLI Commands

Run these in PowerShell from the repository root after setup. Use the same environment and `CHRONICLE_HOME` as the web app.

```powershell
& $py -m src.engine --thread cli
& $py -m src.engine --thread cli --trace --ask "/calc sqrt(81)"
& $py -m src.ingest .\samples\project-aurora.pdf --thread cli
```

The first command opens chat. The second runs one request and shows the route and call counts. The third indexes a PDF in that conversation. Use `--help` for all [CLI options](docs/guides/operations.md#command-line).

| In chat | Command | Effect |
| --- | --- | --- |
| Quit | `/quit` or `/exit` | End the CLI session. |
| Reset | `/clear` | Clear model context and the summary. Visible history and files remain. |
| Stats | `/status` | Inspect conversation, memory and document counts. |
| Teacher | `/mode Teacher Mode` or `/teach recursion` | Switch to tutoring or begin with a topic. |
| Coder | `/mode Python Coder` | Request typed Python with docstrings. |
| Default | `/mode General Assistant` | Return to the default mode. |
| Profile | `/name Mira`, `/prefer short answers`, `/note I use Python.`, `/memory` | Choose facts to share across chats with memory enabled. |
| Documents | `/search-docs Aurora budget`, `/ask What is Aurora’s budget?`, `/summarize` | Fetch passages, ask a grounded question or summarize the library. |
| Utilities | `/calc sqrt(81)`, `/clock`, `/pdf last` | Calculate, check local time or export the previous reply. |
| Web | `/search Python documentation` | Send the query to DuckDuckGo when online search is enabled. |
| Retention | `/retention` | Preview [memory and deletion controls](docs/guides/memory.md). |

## Architecture

[![MemoryAgent routes a request to a direct action, General Chat or document retrieval. Allowed memory helps build the prompt. Ollama proposes an answer or tool call, and Chronicle checks permissions and citations.](docs/assets/architecture/chronicle-architecture.svg)](docs/assets/architecture/chronicle-architecture.svg)

| Ask in General Assistant | What happens |
| --- | --- |
| `Calculate 24 / 6` | **2A · Direct action.** The calculator returns 4 without Ollama. |
| `What is the capital of India?` | **2B · General Chat.** With no matching file, Ollama can answer from its training. |
| `What is Aurora’s budget?` | **2C · Document RAG.** With the [Aurora brief](samples/project-aurora.md) in this chat, Chronicle searches it before generation and checks the [citation](docs/guides/documents.md#evidence-and-coverage). |

**Files stay in their original chat.** Reopen that conversation from the sidebar and type `/status` to see its indexed documents. Deleting the chat removes its files from search. To require a document answer even for a vague follow-up, start with `From my files,` or use `/ask`. [How routing works](docs/guides/operations.md#which-path-runs)

### Tech stack

| Layer | Components | Responsibility |
| --- | --- | --- |
| Interface | Chainlit, CLI | Chat, settings, uploads and exports. Chainlit uses FastAPI for its web routes. |
| Application API | [Django](docs/guides/backend.md), Uvicorn | Authentication, conversation access, memory, files and tool permissions |
| Memory | SQLite, [memory controller](docs/guides/memory.md) | Profiles, dialogue, summaries and current source versions |
| Embeddings | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Encode each query and passage as a 384-dimensional vector |
| Retrieval | LangChain · ChromaDB | Find up to 20 candidates at a time within the authorized conversation |
| Reranking | [MS MARCO MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | Score query–passage pairs locally and return up to five document passages per page |
| Generation | Ollama · [Hermes 3 8B](https://ollama.com/library/hermes3:8b) | Generate replies and propose tools through ChatOllama |

[Model details](docs/guides/backend.md#local-generation) · [Which requests skip the model?](docs/guides/operations.md#which-path-runs) · [Retrieval-augmented generation (RAG)](docs/guides/documents.md)

## 🔧 Available Tools

[Tool policy](src/agent/tools.py) · [Memory permissions](docs/guides/memory.md) · [Command reference](docs/guides/operations.md#chat-controls)

| Tool or action | Purpose | Inputs |
| --- | --- | --- |
| `evaluate_math_expression` | Evaluate restricted arithmetic | `expression` |
| `get_current_datetime` | Read local date, time and UTC offset with `/clock` or a local time question | None |
| `search_knowledge_base` | Search this chat’s indexed passages | `query`, optional `offset` |
| `recall_search` · `archive_search` | Page through dialogue or archival records | `query`, optional cursor, limit and range |
| `archive_insert` | Save a literal excerpt with permission | `text` |
| `working_append` · `working_replace` | Request an authorized profile edit | `field`, `value`, plus `old` for replacement |
| `update_core_memory` | Record an explicit user profile change | `statement`, such as `Call me Mira` |
| `fetch_coding_guidelines` | Read Python, JavaScript or TypeScript guidance | `language` |
| `activate_teacher_mode` | Start tutoring with `/teach` | `topic` |
| `save_summary_to_pdf` | Export a user-selected reply or text with `/pdf` | `filename` fixed to `report.pdf`, approved `content` |
| `perform_web_search` | Request DuckDuckGo results via `/search` when enabled. [Provider limits](docs/guides/operations.md#if-a-step-fails) | `query` |

**File answers** use source excerpts. The [permission checks](docs/guides/security.md#when-a-file-is-the-source) exclude the clock, calculator and coding guides for these answers. To calculate with numbers from a file, check the cited passage and use `Calculate` in a separate message.

## 🎭 Agent Modes

Choose **Settings → Assistant mode → Confirm**. Each mode changes the instructions. Permissions remain separate.

| Mode | What it asks the assistant to do |
| --- | --- |
| General Assistant | Answer questions directly and use tools when needed |
| Web Researcher | Use supplied sources. Online search still needs an explicit request. |
| Teacher Mode | Explain with an analogy and ask a guiding question |
| Python Coder | Suggest typed Python with docstrings in code blocks |
| JavaScript Coder | Prefer `const`, strict equality and fenced examples |
| Code Reviewer | Look for bugs, risks, fixes and missing tests |

## Safety and recovery

| Risk | What Chronicle enforces |
| --- | --- |
| Code execution | [Arithmetic allowlist](src/agent/tools.py) checks syntax, functions and numeric bounds. Generated Python and JavaScript are displayed as text. |
| Path traversal | [File handling](src/retrieval/documents.py) checks extensions and filenames, uses managed paths and restricts downloads by owner and thread. |
| Prompt injection | [Execution checks](docs/guides/security.md) recheck tool grants and arguments. Document text cannot approve external searches, exports or memory edits. |

**Isolation limits** · The API listens on loopback and web search starts disabled. The calculator uses a restricted syntax tree. PDF parsing runs in a separate process with time and memory limits. Chronicle provides no general code sandbox and installs no host firewall rules. [Security model](docs/guides/security.md)

**Backups** · [Save, verify and restore a workspace](docs/guides/recovery.md) · [Paired safety checks](docs/guides/safety.md)

## Evaluation

**288 of 500 saved responses passed in full (57.6%).** The study covers ten categories, including general knowledge, code, memory, missing evidence and restricted actions. Each question counts once. Linked turns stay in conversation order.

| Full pass | Partial | Fail | Insufficient evidence |
| ---: | ---: | ---: | ---: |
| 288 (57.6%) | 71 (14.2%) | 119 (23.8%) | 22 (4.4%) |

[![Number of questions and example tasks in each of the ten categories](docs/assets/benchmarks/coverage.png)](docs/assets/benchmarks/coverage.png)

### Who did what?

| Component | Role |
| --- | --- |
| Hermes 3 8B via Ollama | Generated responses or proposed actions on 405 requests. The other 95 ended without generation. |
| Chronicle | Selected context, retrieved files, enforced permissions and executed approved actions. |
| Python evaluation harness | Matched saved turns to prompts, checked exact outputs, traced calls and calculated scores and latency. |
| Codex | Reviewed responses against reference facts, calculations, code requirements, source passages and recorded effects. |
| Ragas | Cross-checked context precision and recall using passage IDs. |

[![Pass, partial, fail and unclear counts by category for all 500 queries](docs/assets/benchmarks/controls.png)](docs/assets/benchmarks/controls.png)

**Document RAG passed 38/40.** Numerical problems passed 43/58. Coding passed 12/55, with another 22 partial answers. [Where math and coding lost credit](docs/evaluation/README.md#where-math-and-coding-lost-credit) · [Hermes usage by category](docs/evaluation/README.md#where-did-hermes-run)

### Raw Hermes vs Chronicle

Across **135 of those same questions**, saved Chronicle responses earned **62 full passes (45.9%)** and isolated Hermes responses earned **47 (34.8%)**. General knowledge accounted for the gain. Coding tied at 12/55. Chronicle also had more outright failures on this subset, 41 versus 30.

[![135 matched questions. Chronicle alone passed 25, raw Hermes alone passed 10, both passed 37 and neither passed 63.](docs/assets/benchmarks/paired.png)](docs/assets/benchmarks/paired.png)

[Paired results](docs/evaluation/README.md#raw-hermes-vs-saved-chronicle) · [How the comparison works](docs/evaluation/protocol.md#comparing-hermes-and-chronicle) · [Current application behavior](docs/evaluation/README.md#current-application-behavior)

### Retrieval and grounding

| Check | Result | Interpretation |
| --- | ---: | --- |
| Context precision / recall / F1 | **59.1% / 100% / 70.8%** | Per-question means over 32 answerable document queries |
| Relevant source ranked first | **31/32 → 32/32** | Cosine search compared with filtering and reranking |
| Required evidence visible | **36/36** | All required passages reached the model |
| Verbatim citations | **38/38** | Every quote matched a visible passage |
| Relevant citations | **36/38** | Two genuine quotes missed the requested fact |
| False answers on missing facts | **2/8** | Chronicle abstained in the other six cases |

[![Visible context precision improved from 37.5% to 59.1% with recall at 100%](docs/assets/benchmarks/retrieval.png)](docs/assets/benchmarks/retrieval.png)

Search returned related text even when a fact was absent. These cases show why a matching citation alone cannot prove that the answer is correct. The missing-fact rate applies to these eight cases only.

[![Chronicle answered all 32 supported requests and correctly abstained on six of eight missing facts](docs/assets/benchmarks/grounding.png)](docs/assets/benchmarks/grounding.png)

### Latency

The median agent turn took **5.95 s** and P95 was **41.44 s**. The 405 turns that called the model took **6.99 s** at the median. Measurements exclude browser rendering and grading.

[![Response times across 500 agent turns, including chat, document retrieval and local actions](docs/assets/benchmarks/latency.png)](docs/assets/benchmarks/latency.png)

[Results by category](docs/evaluation/README.md#results-by-category) · [Retrieval and Ragas](docs/evaluation/README.md#retrieval-and-grounding) · [Safety results](docs/guides/safety.md) · [Interactive report](docs/assets/benchmarks/index.html)

### Tests and benchmarks

[GitHub Actions](.github/workflows/offline.yml) runs the offline tests and rebuilds a synthetic benchmark report on Windows and Linux. The workflow uses public examples without calling Ollama or accessing private conversations. The [500-query study](docs/evaluation/README.md#500-prompt-study) publishes aggregate results only. The public scenarios exercise the scoring code and cannot recreate the private responses.

[Testing guide](docs/guides/testing.md) · [Benchmark commands](docs/evaluation/README.md#reproduce-a-run) · [Retrieval diagnostics](docs/guides/documents.md#diagnostic-benchmark)

## 📁 Project Structure

Run [`python app.py`](#quick-start) to open Chainlit chat. The [launcher commands](docs/guides/operations.md#launcher-commands) also start the Django API, check the setup or play the demo.

```text
Chronicle-Infinite-Memory-LLM-Agent/
├── app.py                    Local launcher and workspace setup
├── src/
│   ├── ui/                   Chainlit chat, history, settings and assets
│   ├── api/                  Django routes, attachments and background jobs
│   ├── agent/                Request routing, prompts, Ollama and tool calls
│   ├── core/                 Identity, permissions and service configuration
│   ├── memory/               Core memory, recall, archives and context limits
│   ├── files/                Upload checks, isolated PDF reading and exports
│   ├── retrieval/            MiniLM, ChromaDB, LangChain and reranking
│   ├── storage/              SQLite, event history, retention and recovery
│   ├── evaluation/           Benchmark runners, grading, metrics and charts
│   ├── tests/                Agent, browser and release checks
│   └── engine.py, ingest.py  Terminal chat, document import and reindexing
├── samples/                  Stargazing notice and Aurora revision exercise
├── docs/
│   ├── README.md             Documentation index
│   ├── research/             MemGPT concepts and their implementation
│   ├── guides/               Chat, uploads, security, backups and recovery
│   ├── evaluation/           Scoring methods and published results
│   └── assets/               Demo, architecture, screenshots and charts
├── .github/workflows/        Offline checks on Windows and Linux
├── .env.example              Local configuration examples
├── requirements.txt          Runtime dependencies
├── pyproject.toml            Optional evaluation and development packages
└── README.md                 Setup, chat commands and evaluation results
```

**Follow a document question** · [Route the request](src/agent/runtime.py) → [Retrieve passages](src/retrieval/retriever.py) → [Rerank matches](src/retrieval/reranking.py) → [Cite evidence](src/retrieval/evidence.py)

[Sample documents](samples/README.md) · [Memory guide](docs/guides/memory.md) · [MemGPT mapping](docs/research/memgpt.md) · [Evaluation results](docs/evaluation/README.md) · [Documentation](docs/README.md)

**Project files** · [Runtime dependencies](requirements.txt) · [Development dependencies](pyproject.toml) · [Security and permissions](docs/guides/security.md) · [Testing guide](docs/guides/testing.md)

Chronicle keeps private data in `CHRONICLE_HOME` (default `~/.chronicle`). The `chronicle.sqlite3` database stores chats, profiles, documents and events. The `vectors/`, `runtime/` and `evaluations/` folders stay in the same private workspace.

## Privacy and limits

- Keep Chronicle on loopback. The pinned [Chainlit frontend](https://github.com/Chainlit/chainlit) is archived upstream.
- Web search starts disabled. Only an explicit `/search` sends the query to DuckDuckGo. If the provider asks for verification, Chronicle stops. [Security controls](docs/guides/security.md)
- Protect the workspace and downloads. Removing a document stops retrieval. Historical replies and exported files can remain. [Retention](docs/guides/memory.md)

[Documentation](docs/README.md) · [Supported files](docs/guides/documents.md) · [Recovery](docs/guides/recovery.md) · [License and attribution](docs/guides/notices.md)
