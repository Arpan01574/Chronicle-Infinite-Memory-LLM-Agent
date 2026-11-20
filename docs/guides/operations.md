# Operating Chronicle locally

[Start here](../../README.md) · [API](backend.md) · [Files](documents.md) · [Recovery](recovery.md) · [Troubleshooting](#if-a-step-fails) · [Development checks](testing.md)

## Start a private workspace

Use a fresh Python 3.13 environment. The commands below run in PowerShell at the root of the checkout. Choose a new private directory for each independent installation. The default model needs a running local Ollama service. Install model weights and prepare the embedding cache while you have internet access. After preparation the normal document workflow works offline.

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

Open `app.py` in VS Code and click **Run Python File** or run `python app.py`. The launcher looks for `.venv-local` and then `.venv` beside the file before using the current interpreter. This works when the terminal is in the parent directory and VS Code runs the file by its full path.

1. Chronicle creates a private local workspace on first launch. It reuses an existing owner, memory, files and conversation history automatically.
2. Django and Chainlit start locally. The launcher opens chat in the default browser on port 8020 with a single-use link. No account form or password is required.
3. Keep the terminal open while chatting. Press `Ctrl+C` to stop. To start again after signing out or session expiry, stop the running process and run `app.py` again.

Keep the workspace outside Git and private to one local operator. Chronicle checks the current process for `CHRONICLE_HOME` first. If it is absent on Windows, Chronicle reads the saved user environment setting, even in an editor opened before the setting was added. Otherwise it defaults to `~/.chronicle`. Use the same absolute path for the app, CLI and backups. See [configuration options](../../.env.example).

Run `/calc sqrt(81)` first. Expect `9.0` without a model request. Then try the [Aurora walkthrough](../../samples/README.md). To inspect the path independently, open a second PowerShell terminal in the same directory. This creates a separate CLI thread in the same workspace.

```powershell
$py = Join-Path $PWD '.venv-local\Scripts\python.exe'
& $py -B -m src.ingest .\samples\project-aurora.pdf --thread aurora
& $py -B -m src.engine --thread aurora --trace --ask "/search-docs Project Aurora budget"
& $py -B -m src.ingest .\samples\project-aurora-update.md --thread aurora --replace project-aurora.pdf
& $py -B -m src.engine --thread aurora --trace --ask "/search-docs Project Aurora budget"
```

Read section 02 in the current passages. Expect INR 250,000 before replacement and INR 300,000 afterwards. Read the trace on standard error. Both searches should have zero generation calls. A prior answer in history records what was true when it was sent.

## Launcher commands

| Command | Result |
| --- | --- |
| `python app.py` | Open chat directly in the default browser. Creates a local identity on first use. |
| `python app.py init` | Optional setup for a separate password-authenticated headless workspace. |
| `python app.py serve` | Start both services for a password-authenticated workspace without opening a browser. |
| `python app.py prepare` | Download and cache the local retrieval models. |
| `python app.py backend` | Serve the API alone on loopback port 8021. |
| `python app.py doctor` | Check dependencies, owner, storage, local model, embeddings and PDF support. A writable new workspace is identified separately until its first database access. |
| `python app.py videos` | Open the narrated demo without initializing a workspace or starting either service. |

## Which path runs

![Direct actions, General Chat and file questions share one controller](../assets/architecture/chronicle-architecture.svg)

The [MemoryAgent controller](../../src/agent/runtime.py) selects the initial route. A calculator request or an exact profile read can finish locally. General Chat sends the prompt to Ollama and can request a permitted tool later. Memory is context for the model and can be used with either general chat or document retrieval.

When retrieval is off or the document library is empty, General Assistant recognizes a narrow set of standalone public questions about releases, authorship, capitals and currencies. It omits the profile and model tools on that turn. Personal references, explicit file requests and follow-ups keep the ordinary routing checks.

For standalone coding requests, Chronicle can remind the model about exact identifier spelling, type annotations, input validation and concurrency bounds. These reminders stay with the user message sent for generation. The stored question remains unchanged. Code generation has no tool access on this path. Check the returned interface and behavior before using a sample. Chronicle never runs generated code.

With retrieval enabled, **General Assistant** checks ordinary questions against active file names, titles and opening passages in this chat. A distinctive file or project name narrows the search to matching files. A weaker topic match starts a search across the active files in this conversation. Both searches happen before the first Ollama call. [Matching rules and limits](documents.md#automatic-file-questions)

Django owns the API, authorization and persistence. Chainlit and the CLI send requests. An upload passes through the parser, splits into passages and receives local 384-dimensional MiniLM vectors. SQLite owns the original, readable passages and active version. One backend writer applies pending changes to embedded ChromaDB. A question uses the same encoder and a LangChain retriever to resolve current, conversation-scoped passages. The controller assembles the prompt **after** retrieval. Authorized tool results go through context planning again before another model call. See [context pressure and recall](memory.md) for warning, recursive summaries, yield and deletion.

| Try in a synthetic thread | What to check |
| --- | --- |
| `Quote my saved preferences.` | [Read the exact field](memory.md#read-a-saved-value-exactly) from the profile without generation. |
| `Calculate 24 / 6` or `/calc sqrt(81)` | A validated expression runs locally with no retrieval or generation. |
| `Evaluate cos(0) + sqrt(16).` | A complete expression uses the same arithmetic allowlist. Sentence punctuation is removed before parsing. |
| `What is 5% of $300?` | The calculator uses the explicit amount and retains the currency symbol. |
| `What time is it?` or `/clock` | Local date and time include the host's UTC offset. A question about a particular foreign time zone stays in chat. |
| `Search archival memory for shuttle` | Searches literal text in the current thread’s archive if memory and retrieval are enabled. Narrow the search when more entries exist. |
| `Sort 9, 11, 2 in ascending order.` | A bounded numeric sort uses the supplied literals. Word reversal, vowel removal, literal case changes and initials can also finish locally. |
| `Output the initials of Green Harbor Society in capitals.` | Returns `GHS` locally. A reference to a saved name still needs context. |
| `Search the web for train times` | Explains the online setting or asks for the explicit search command. No query is sent. |
| `From my files, where will the stargazing group go if the sky is cloudy?` | The same evidence checks as `/ask` apply. Attach the [club notice](../../samples/stargazing-night.txt) first. |
| `/search-docs Project Aurora budget` | Passage text and source references come directly from local search. |
| `/ask What is Project Aurora’s budget?` | The assistant uses relevant evidence and checks citations. An empty or irrelevant library can stop before generation. |
| `/ask Who supplied the vendor contract?` in an empty thread | No document answer and no generation. In the populated sample the vendor is also unspecified. |
| `What is Aurora’s budget?` | With [the brief](../../samples/project-aurora.md) indexed, the controller searches it before the first model call. |
| `What is the capital of India?` | In that same chat, General Chat can answer without querying Chroma. |
| `Use the knowledge base tool to check Aurora’s allocation.` | A model can choose a permitted lookup, then receive the tool result. Inspect the trace to see whether it did. Use the direct search command when retrieval must happen. |

Use `--trace` on a single CLI turn to compare retriever, Chroma and generation calls. File summaries can read selected passages without a vector query. A repeated operation can return a saved result. Do not treat either case as evidence that every question searches the index.

## Chat controls

Choose General Assistant, Web Researcher, Teacher Mode, Python Coder, JavaScript Coder or Code Reviewer in settings. In the CLI, try `/mode Teacher Mode`. A mode changes how the assistant responds. It cannot grant tool permissions or run generated code.

| Goal | Controls |
| --- | --- |
| Manage a profile | `/prefer concise answers`, `/memory`, `/memory preferences`, `/forget preferences` |
| Share a fact across chats | `/note I use Python.` saves the fact in your profile. Read it with `/memory notes` when memory is on. |
| Inspect the thread | `/status`, `/retention` and, in Chainlit, `/archives` |
| Search or ask | `/search-docs` returns passages. `/ask` requests an answer grounded in the file. |
| Calculate or teach | `/calc sqrt(81)` and `/teach cosine similarity` |
| Save the latest reply | `/pdf last` exports the reply as written. Check the contents before sharing. |

Use `Teacher Mode: Explain recursion` for one guided reply in General Assistant. Use `/teach recursion` to keep Teacher Mode active. A standalone code review receives the snippet as text with no tools available. A document request still uses its selected sources.

Try `Show TypeScript coding guidelines` for a built-in guide or `Use the calculator to compute 18 * 7` for bounded arithmetic. Neither request requires model generation. The model can also request the current time and coding guidelines. Model-initiated profile edits and archive writes need the relevant session permission. Forgetting preferences clears active context across this workspace. See [memory and retention](memory.md).

## Command line

Use the same private home in a second terminal at the repository root. The CLI joins the running backend or starts one for the duration of a command. These commands use a separate conversation called `cli`.

```powershell
$py = Join-Path $PWD '.venv-local\Scripts\python.exe'
& $py -B -m src.ingest .\samples\project-aurora.pdf --thread cli
& $py -B -m src.engine --thread cli --trace --ask "/search-docs Project Aurora budget"
& $py -B -m src.engine --thread cli
```

Use `--thread` to choose the conversation, `--ask` to run one prompt and exit, and `--trace` to print routing details to standard error. Model-initiated profile and archive changes are disabled by default. The optional `--allow-memory-writes` and `--allow-archive-writes` flags grant those permissions for this session.

The trace should show one retriever call, one Chroma query and zero generation calls for the indexed sample. Exit interactive chat with `/quit`. For API-only use, stop the combined launcher and run `& $py app.py backend --backend-port 8021`. Keep the API on loopback and use the [session authentication procedure](backend.md#access).

See [configuration defaults](../../.env.example). Set variables in the launching shell. To keep a custom app name or description, see [local interface settings](backend.md#local-interface). The launcher regenerates the runtime UI under the workspace.

## If a step fails

| Symptom | What to do |
| --- | --- |
| Browser shows a launch notice | The plain address does not sign you in. Close the running launcher with `Ctrl+C` and run `app.py` to open a fresh link in the default browser. |
| Workspace contains files but has no owner | Check `CHRONICLE_HOME`. Restore the matching `owner.json` from your [backup](recovery.md) or select a new empty workspace. Chronicle leaves existing data in place. |
| The UI port is busy | Leave its owner running. Choose a free port with `python app.py --port 8120`. The backend uses its own port. |
| Workspace is locked | Close duplicate launchers or let CLI commands join the running backend. Stop the writer before maintenance. Keep lock and endpoint files intact. |
| DuckDuckGo requires verification | Open DuckDuckGo in a browser yourself, or attach a public text source and ask about it locally. Chronicle makes no automatic retry. |
| Missing document answer | Run `/status` in the conversation that received the upload. Reopen that chat from the sidebar or attach the original here. Use `/search-docs` with a distinctive phrase to inspect matches. |
| Deleted conversation link | A saved link to a deleted thread opens a new chat with default settings. The previous transcript stays deleted. |
| Model unavailable | Check `ollama list`, the service on loopback port 11434 and `CHRONICLE_MODEL`. The installed model must support the chosen context. Check `doctor` again. Commands and direct passage search can still work. |
| Embedding cache unavailable | Run `python app.py prepare` as the same OS user during a connected setup window. Recheck the six ONNX cache files under `~/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx` through `doctor`. |
| Cross-encoder unavailable | Run `python app.py prepare` to cache the pinned model and tokenizer under `~/.cache/chronicle/ms-marco-MiniLM-L6-v2/`. Check `python app.py doctor`. Set `CHRONICLE_RERANK=0` before starting a new backend if you explicitly want cosine-only retrieval. [Retrieval settings](documents.md#local-reranking) |
| Index pending or incompatible | Inspect `/status` and try `/cleanup`. Before a rebuild, make a stopped [backup](recovery.md). Test `python -m src.ingest --thread aurora --rebuild` on a restored copy. Verify counts and an old and a revised passage. |
| Blank or unreadable PDF | Supply a text PDF or UTF-8 file. For exports, set `CHRONICLE_FONT` to a licensed local TrueType font covering all required glyphs before starting the backend. Check the downloaded PDF. |
| Schema or restore error | Keep the active workspace intact. [Verify and restore the snapshot](recovery.md) in a separate directory. |

## Scope and privacy

Stop the launcher with Ctrl+C. Check [retention and deletion](memory.md) before removing a thread or document. Downloads, external originals, old snapshots and raw evaluation runs can survive deletion. Protect the whole workspace including its owner record, SQLite files, vector directory, generated UI files and exports.

Use [security controls](security.md) for explicit search approval and session-only memory grants. A document cannot grant a tool permission. Web search needs both an enabled backend and the explicit `/search` command. It discloses the exact query to the configured provider. Keep it disabled for local work. The separate Ollama daemon has its own privacy settings. Set `OLLAMA_NO_CLOUD=1` on the server and verify the daemon configuration before using sensitive inputs. Inspect [generation settings and tracing](backend.md) before changing any provider or logging options.
