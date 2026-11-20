# Local Django API

Run `python app.py` to open chat directly. The desktop launcher creates a local identity on first use. For an API-only installation, initialize a new workspace once with `python app.py init`. Start the independent API with `python app.py backend --backend-port 8021`. Use a free port distinct from the chat UI, which defaults to 8020. Keep the single worker on the same trusted machine. This interface is for server-side clients. Do not expose it on a LAN, proxy it to the web or send its token to browser code.

## Which service handles the request?

The [Chainlit interface](../../src/ui/chat.py) uses its FastAPI web server for the browser session, middleware and file responses. The CLI bypasses that interface. Both clients send requests to the same Django application API. Django checks the session and thread, dispatches work to the memory controller and manages stored state. ChromaDB runs embedded in the backend process.

## Access

Both `python app.py` and `python app.py serve --port 8020` hold an exclusive workspace lock and start one Django worker on an available loopback port. Use `--backend-port` for a fixed distinct port. The launcher verifies an authenticated request before starting Chainlit. A second launcher fails while the workspace is owned. Use Ctrl+C in the launcher terminal to close the UI and API. Initialization and maintenance also require exclusive access. Recovery always publishes into a new directory.

CLI chat and ingestion use the same HTTP interface. If the workspace is idle they run a temporary backend. While the service is running, `runtime/backend.json` holds the port and two independent random credentials. Treat that file like the owner file. The server-side clients verify a fresh challenge against the service identity before sending credentials. The CLI uses a separate operator credential to obtain a short-lived session. Chainlit uses a regular UI session. The browser receives neither the CLI operator credential nor the Django bearer token. Keep the directory private to your OS account. A process with workspace access is trusted. After a crash the next lock holder rotates the credentials. A stale file alone cannot claim ownership.

### Desktop launch

The launcher sends the browser a random, single-use ticket in a URL fragment. The [startup script](../../src/ui/assets/desktop.js) removes the fragment from browser history and posts the ticket to the local UI. Chainlit exchanges it with the verified backend for a regular session and sets a signed cookie. The [backend](../../src/api/backend.py) accepts the ticket once within two minutes. A saved address cannot open a fresh session on its own. Restart the launcher after sign-out or session expiry.

A fresh desktop workspace has an internal owner named `local` and no password verifier. Existing owner records remain unchanged. The desktop launcher trusts the OS account with access to the workspace, including workspaces previously initialized with a password.

### Password-authenticated API setup

For a workspace explicitly created with `python app.py init`, follow these steps to connect a server-side client.

Use the literal address `http://127.0.0.1:8021/api/v1/` with the selected port. Disable proxies, redirects and retries. Check that you started and control the listener before supplying credentials. Avoid shell history, URL arguments and debug dumps. The API rejects foreign host headers, browser origins, cookies and query strings. Django debug pages are disabled. JSON requests require UTF-8 and a single object with unique keys, at most 65,536 bytes within ten seconds. Use empty bodies for GET and DELETE.

1. GET `ready` returns the process status. POST `sessions` with the initialized username and password in a JSON object. The owner verifier limits authentication to two simultaneous checks and throttles after five failed checks within one minute.
2. Keep the returned token in client process memory. Supply `Authorization: Bearer <token>` on each private request. A token lasts up to 15 minutes, is scoped to the initialized owner and expires on backend restart. The server keeps its digest in memory. Django uses an independent process secret. Chainlit's cookie secret has no authority here.
3. POST `threads` with `{}` to get a thread ID. POST `threads/{id}/turns` with `{"operation":"example-01","prompt":"/calc sqrt(81)"}`. A successful result contains the answer `9.0`. Keep the operation ID for retry of the same input. Reusing it for a different prompt returns a conflict.
4. GET `threads` lists conversations and GET `threads/{id}/history` returns committed turns in order. GET `diagnostics` runs dependency and local readiness probes without generating a response. Use DELETE `sessions/current` to revoke the token and stop its outstanding work.

The backend accepts no ambient credentials. It requires an explicit bearer header and supplies no browser cookie or CORS permission. Django's cookie-based CSRF workflow does not apply to these requests. Keep CSRF validation on any future cookie-authenticated endpoint. A process with local file access remains inside the trust boundary.

Chronicle manages one [SQLite workspace](recovery.md) for each local owner. Django serves the API using this database. Model generation and document indexing have independent prerequisites. A healthy API can serve arithmetic and history while the model is unavailable.

## Local interface

The launcher builds the chat interface from the pinned Chainlit distribution and the reviewed `src/ui/ui.toml` on each start. It copies the local theme, accessibility script, icons and onboarding text into the workspace runtime directory. Generated files there can be replaced on restart.

To retain a custom name or description, stop the app and keep a backup of the operator file. The launcher reads `ui/.chainlit/config.toml` under the private workspace. It accepts plain text for `name` and `description` in its `[UI]` section. The launcher leaves that file unchanged and supplies the loopback address, upload policy, local assets and telemetry settings from reviewed defaults. Never copy credentials or generated translation files into Git.

Open **Conversation settings** to select a mode and toggle retrieval or profile use for this chat. Model write permissions are session grants. Switching off memory also clears those grants. Use `/memory` and `/archives` to inspect the workspace profile and the current conversation’s archival notes. Read `/status` for library, transcript and model-context counts. The most recent request counts describe what was actually sent. Recent candidates can be omitted to fit a smaller model window.

After replacement or removal, check the active source again. Previously displayed replies and downloaded files can remain on screen or disk. Reload the conversation after removal or purge. Expired file links can no longer fetch their old content. Only the current source can open a fresh preview.

## Local generation

| Job | Local model | Verified configuration |
| --- | --- | --- |
| Generate replies | [Hermes 3 8B](https://ollama.com/library/hermes3:8b) through Ollama | The tested `hermes3:8b` installation reports `Hermes-3-Llama-3.1` and Q4_0 quantization. [Nous Research](https://huggingface.co/NousResearch/Hermes-3-Llama-3.1-8B) identifies Llama 3.1 8B as the base model. |
| Embed queries and passages | [Sentence Transformers all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | [Chroma’s encoder](../../src/retrieval/documents.py) runs the model locally through ONNX Runtime. It emits 384 values per input. The separate `sentence-transformers` Python package is unnecessary here. |

The [default chat model](../../src/core/config.py) can be changed with `CHRONICLE_MODEL`. The [embedding contract](../../src/retrieval/indexing.py) is independent. A direct passage lookup can run with the prepared encoder while Ollama is stopped.

Chronicle uses [LangChain ChatOllama](https://docs.langchain.com/oss/python/integrations/chat/ollama) for ordinary responses, tool follow-ups and summary batches. The controller assembles the system message, memory, available tools and evidence. It validates a single tool request before deciding whether it may run. For grounded document replies the [Ollama response schema](https://docs.ollama.com/capabilities/structured-outputs) restricts claims to visible passage IDs and tool calls to the current grants. For a simple automatically matched question, the model can select complete sentences from the visible passages or return no claims. The controller checks the tool permissions, quotation and citation independently. Ordinary chat and maintenance requests retain their original formats.

The [retriever](../../src/retrieval/retriever.py) implements LangChain’s `BaseRetriever` over ChromaDB. Both retrieval and [generation](../../src/agent/llm.py) use LangSmith’s `tracing_context(enabled=False)` to keep tracing off, even when the parent environment enables it. The SDK is a runtime dependency. Chronicle uses local [evaluation reports](../evaluation/README.md) and requires no LangSmith account or key.

Generation uses one non-streaming POST to the loopback Ollama service per decision. The adapter disables redirects, proxy inheritance, tracing and automatic retries. It checks tool arguments against the original response and passes correlation IDs through LangChain. The pinned Ollama SDK carries tool results by role and message order on the wire. Chronicle records the [completion reason, token counts and durations](https://docs.ollama.com/api/chat) separately from the readiness and tokenizer metadata requests. It discards incomplete answers. Keep cloud features disabled on the local daemon as described in the [setup guide](../../README.md).

## Operations and files

Turn responses expose `routing` with the route, generation provider, retrieval calls, Chroma queries and generation calls for the current execution. `chat` covers ordinary conversation. A document lookup requested by the model during chat produces `tool_search`. Explicit and automatically matched file questions use `grounded`. A direct `/search-docs` lookup returns `passages` with zero generation calls. The returned source IDs and quotations come from the authorized conversation. Raw retrieval traces stay in the backend. A replay can return a cached receipt without executing the route again.

For an explicit online search, `web_verification` means DuckDuckGo requested an interactive check. `web_unavailable` means no usable response arrived. Both return HTTP 502. The agent skips generation and does not replay the request. A successful search with no matches returns HTTP 200 and an empty-result message.

Each turn takes a fresh client `operation` ID of up to 100 ASCII letters, digits, underscores or hyphens. A retry with the same authenticated session and identical payload returns its existing work ID and status. A completed answer comes from the committed receipt. Read-only reports without a persistent answer expire on replay. GET `operations/{id}` inspects work. POST `operations/{id}/cancel` with `{}` requests cancellation. Check the final status to distinguish a stop in progress from a turn already committed. A disconnected turn signals cancellation. A different login can reopen history but cannot take over an operation from an old session.

The following paths are relative to `threads/{thread}/`. GET `history` supplies the saved dialogue, display steps, file handles and a two-integer revision. Pass this revision in a turn to reject intervening changes. PATCH requests for settings and memory require the most recent revision. A conflict requires reading the updated state before deciding on a new request.

| Resource | Request |
|---|---|
| `documents` | GET lists active versions. POST streams one TXT, Markdown or text PDF, up to 5 MiB in 20 seconds. Use `application/octet-stream` and a percent-encoded display filename in `X-Document-Name`. Paths are rejected. |
| `passages/{version}/{position}` | GET returns a single current passage at a zero-based position. It requires the owning thread and enabled retrieval. Replaced and removed versions become unavailable. The response cannot be cached. |
| `documents/{source_id}` | PUT replaces a document with the same binary transport and the current version in `If-Match`. DELETE also requires this version. Confirm removal with `X-Confirm-Remove` or purge with `X-Confirm-Purge` set to that source ID. Check the returned pending cleanup count. |
| `turns` | Supply up to five active version IDs in `versions` to pin a question to the selected documents. For a file-only summary set `summary` to true and provide a nonempty summary prompt. |
| `files/{id}` | GET returns an authorized attachment or PDF as a private download. A replaced or retired source no longer grants access through its active attachment handle. |
| `files/{id}/export` | The CLI operator can POST `{}` to deliver a committed PDF to the managed exports directory. Only the generated filename is returned. |
| `rebuild` | The CLI operator can POST `{}` to rebuild the thread from its stored originals. |
| `settings` | GET current settings. PATCH a revision and one or more of `mode`, `retrieval` and `memory`. |
| `consents` | POST an `allow` list containing `working`, `archive`, both once each, or neither to withdraw approval. See [permissions and limits](security.md). |
| `memory`, `archives` | GET working memory and provenance, or the thread's archived notes. PATCH memory with a revision and a single explicit profile `command`. |
| `revocations` | POST a revision, `kind` of `archive` or `memory`, the note ID or field in `id`, and the same value in `confirm`. |
| `steps/{step}` | PATCH `favorite` or DELETE the linked pair with the step ID in `X-Confirm-Purge`. A client cannot rewrite the stored answer. |
| `steps/{step}/feedback` | PUT a `value` of 0 or 1 and an optional short comment. DELETE clears feedback. |

PATCH the thread itself with a `title` to rename it. DELETE the thread with its ID in `X-Confirm-Purge` to remove the conversation. Skipping confirmation returns a denial. Use a disposable workspace when rehearsing deletion.
