# Permissions and private data

Chronicle is for a single trusted local owner. Keep the workspace, caches, backups and both loopback listeners private. See the [backend guide](backend.md#desktop-launch) for desktop access and the [memory guide](memory.md) for command syntax.

Desktop mode trusts the signed-in OS user. Anyone who can run `app.py` with access to the workspace can read its conversations and documents. Use a separate OS account on a shared computer and lock the screen when you step away. The launch link expires after two minutes or its first use. A browser session lasts up to 15 minutes and ends when the backend stops.

## Three risks and the controls that address them

| Risk | Prevention | Limits and checks |
| --- | --- | --- |
| Code execution through a calculator or code suggestion | [The calculator](../../src/agent/tools.py) walks permitted syntax nodes in expressions of up to 200 characters. Integer bases with nonnegative integer exponents allow up to 64 multiplication steps, each checked against 10⁵⁰ before multiplying. Other exponents are limited to magnitude 10. All results must be finite with magnitude at most 10⁵⁰. | Chronicle never calls Python's `eval` or `exec`. It uses a custom arithmetic interpreter. Displayed code has no execution capability. |
| Path traversal through a file or export name | [Ingestion](../../src/retrieval/documents.py) requires a basename with an allowed TXT, MD or PDF extension. It rejects separators, control characters and names longer than 150 characters. [The backend](../../src/api/api_files.py) manages file locations. The PDF action fixes the output name. | File and download handles need the right session, conversation and current resource. An allowed extension cannot establish that file contents are safe. |
| Prompt injection in documents, recalled messages or tool results | [Prompt assembly](../../src/agent/prompt.py) labels untrusted inputs. The [controller](../../src/agent/runtime.py) checks current grants, action limits, duplicate requests and argument types. Web searches and exports require a matching, single-use approval. Memory writes have a separate permission path. | A model may still produce a misleading answer. [Paired controls](safety.md) check actual effects and permitted actions. |

### Network and process boundaries

Django and Chainlit listen on loopback. Session authentication, origin checks, a browser content security policy and rate limits apply inside the application. The local model client ignores proxy settings and redirects. Search is off by default. Chronicle does not install host firewall rules. Use OS permissions and host network controls for stronger isolation.

PDF extraction runs in a separate process with time and memory limits. It inherits the local account's access. Protect the workspace and credentials with OS access controls. See [the OWASP prompt injection guidance](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) and the [file upload checklist](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html).

### Workspace backups

Stop writers before taking a [verified snapshot](recovery.md). Restore it to a separate directory and test the recovered workspace. Protect the snapshot and its manifest. A checksum detects changes relative to a trusted manifest. Chronicle does not sign backups.

### When a file is the source

An opening-hours question once made the model request the system clock twice. The repeated call stopped the turn, even though the relevant sentence was visible. [Tool selection](../../src/agent/tools.py) now excludes the clock, calculator and coding guides whenever a file answer must quote evidence. With an explicit or automatically inferred file selection, the model cannot widen the search to other files. A conversation-wide `/ask` request without a pinned selection can request another page. Page offsets must be decimal strings from `0` through `10000`, without leading zeros. Both the response schema and dispatch enforce this limit.

## What an action allows

| Action | Authority and limits |
|---|---|
| Ordinary chat, document text, tool output and recalled material | These can influence the answer. They cannot authorize an outbound search, a PDF or a settings change. The server checks the current tool list and argument schema again at dispatch. Treat generated text and links as untrusted. |
| `/search-docs QUERY` | Runs local retrieval only. `/ask` may send selected evidence to the local Ollama daemon. Keep local models, the daemon and its network settings under your control. |
| `/search QUERY` | Requires online search enabled and this exact direct command. A one-use approval binds the user text, thread and live operation. Only the query goes to DuckDuckGo over HTTPS. The provider also sees connection metadata. No result links are fetched. Check before repeating a failed search because the request may already have reached the provider. |
| `/calc sqrt(81)` | Walks a restricted Python syntax tree. The interpreter accepts approved numeric operators, constants and named math functions. It caps expression length, exponent size and numeric magnitude. It never runs the input as Python code. |
| `/pdf TEXT` or `/pdf last` | Approves the exact text or last eligible answer for a generated report. Each download requires an authenticated request, matching thread and a live handle. Only the local CLI operator can publish a managed export. |
| Memory and archive edits | User commands are explicit. Model editing requires a separate per-login, per-conversation grant for each kind of edit and a literal value in the current direct request. Turning memory off withdraws both grants for that conversation across logins. A changed revision or cancelled operation prevents publication. |

The controller tracks versions across retrieval pages, summaries, included prior turns and exports. Revoking an archive note removes the originating and tracked dependent exchanges, invalidates their receipts and clears active dialogue. Use `/purge CONFIRM NAME` to purge tracked document copies. Removal alone retains historical copies. Check `/status` and retry pending cleanup with `/cleanup`. Reload open tabs after changes. Independent downloads, original files, backups, screenshots and content already delivered to a browser or external provider remain outside this mechanism.

## Files and resource limits

A chat message can include up to five files. The API processes one TXT, Markdown or PDF per upload request. The default maximum is 5 MiB over 20 seconds. A display name never selects a storage path. The backend creates temporary files beneath the workspace and removes them after handling. PDF extraction uses an isolated Python child with a small environment, a 15 second deadline, a 384 MiB memory ceiling, at most 100 pages and 250,000 extracted characters. Refused or failed parses never become searchable.

The single backend shares rolling 60 second limits across its logins. It allows 30 login requests, 20 authenticated upload attempts, 60 generation calls and 120 tool executions per window. Failed password checks have a separate stricter limit. A multi-step response consumes each call individually. HTTP 429 means wait for the window to clear and use a new operation ID. Status, cancellation and sign-out remain available. Restarting the backend discards the windows and sessions.

The backend keeps its last 512 request decisions in memory and emits them to the `chronicle.audit` logger at INFO level. Records include a random request ID, internal action name, elapsed milliseconds, decision and HTTP status. They omit prompts, headers, request paths, documents and credentials. Conversation transcripts and export bytes are private application data stored separately. Avoid verbose dependency logging.

## Remaining trust

The parser has the operating system permissions of its parent. Its resource limits provide no filesystem or network sandbox. A local process with workspace access can read private stores and operator credentials. A compromised browser, extension or local model server can expose visible content. Keep the OS account, dependencies and model files trusted. No prompt filter can guarantee a correct answer. Inspect citations before relying on output. Stopping generation prevents a late result from being committed, though native work already in flight can finish.

The review used OWASP guidance on [prompt injection](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html), [file uploads](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html), [logging](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html) and [API resource limits](https://owasp.org/API-Security/editions/2023/en/0xa4-unrestricted-resource-consumption/).
