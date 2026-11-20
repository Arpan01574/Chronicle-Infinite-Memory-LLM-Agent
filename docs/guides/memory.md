# Conversation history and memory

## Model context

`CHRONICLE_CONTEXT` defaults to 4,096 tokens. Select 2,048 to 32,768 within the installed model's limit. The planner reserves 512 tokens for the response and a 128-token safety margin. Standalone code generation may use 1,024 output tokens when the packed input leaves room for the entire response and the margin. Chronicle accounts for instructions including the enabled tool list, the current question, working blocks, summary, retrieval evidence, complete recent pairs and the full in-progress tool exchange. A required item that cannot fit stops the request.

General Assistant can omit the profile block for a [standalone public fact](operations.md#which-path-runs) when retrieval is off or the document library is empty. This leaves the stored profile intact. Recent conversation and the running summary still follow the normal context budget.

For the tested Hermes template the counter reconstructs the installed model's BPE vocabulary and merges from local model metadata and accounts for ChatML message wrappers and the assistant prefix. It uses the [Llama tokenizer's segmentation rules](https://github.com/meta-llama/llama3/blob/main/llama/tokenizer.py). This template's native tool branch replaces the system instructions, so Chronicle includes the enabled schema in the instructions and requests one JSON object. Unknown templates use an estimate of one unit per UTF-8 byte plus 16 per message and framing. This conservative fallback cannot guarantee the overhead of an arbitrary custom template. MiniLM chunk tokens are separate.

Use `/status` to compare stored pairs with recent candidates and the last model window. Per-request diagnostics include allocations, omitted items, pressure and call count. [Ollama chat counters](https://docs.ollama.com/api/chat) provide measured input, output and completion reason when available. A truncated answer never becomes a completed turn. Verify estimates against these native counts before relying on a new model or template.

A local workspace belongs to one operator. Each conversation has its own thread ID. Opening that thread again creates a new session within the same conversation. Use the same `--thread` value across CLI sessions for continuity, or a fresh ID to isolate a different discussion. Owner profile facts can be shared across this operator's conversations when memory is enabled. Documents, display steps, settings and conversational recall stay in their own thread.

The transcript records visible UI steps, feedback, attachments and generated files. The model reads completed user and assistant pairs from the conversation store. Display messages such as upload progress are separate. An event sequence ties session, operation, turn and attachment versions to those pairs. It records tool names and completion state without duplicating tool arguments, model reasoning or credentials.

Editing a posted message is disabled. Send a correction as a new turn. Removing either linked display step removes the linked pair from model history and its UI steps, attachments and feedback. A history action with an ambiguous step ID is refused. Clearing active context can leave a visible historical transcript. Review retained copies and the [recovery guide](recovery.md) before deleting a workspace.

## Read a saved value exactly

Use `Quote my saved preferences.` or `/memory preferences` to read the current value from SQLite with memory enabled. You can also request `name`, `notes` or `persona`. The app reads one field without a model call. A request for a single note or preference asks for clarification if several are saved. An empty field returns a short notice.

This read behaves like `/memory`. The answer appears in the chat but stays out of saved turns and the model context. Use an ordinary question for an explanation, or ask from your files for a document quotation. Turning off profile memory disables these reads.

## Retention choices

Type `/retention` in chat or the CLI for a preview. Use the source name from `/status`. Commands are scoped to the current conversation except for profile changes and cleanup retries.

| Action | Effect | Retained |
|---|---|---|
| `/clear` | Clears active dialogue across sessions of this conversation | Visible history, profile, library, managed exports |
| `/forget name` | Removes this owner's name and clears active dialogue across the workspace | Historical transcripts and unrelated profile fields |
| `/remove CONFIRM sample.txt` | Removes the indexed source and clears active context | Historical uploads, display excerpts and exports |
| `/purge CONFIRM sample.txt` | Removes all tracked versions of this source, linked exchanges, copies and dependent exports, then clears active context | Other sources and unrelated history |
| Conversation menu Delete or CLI `/delete-thread CONFIRM` | Deletes the thread, library, display history, feedback and tracked files. The ID is retired | Workspace profile and other conversations |

The app tracks which document versions were supplied to a turn and carries dependencies into later turns using that context. A purge can therefore remove follow-ups as well as direct citations. Explicitly uploaded files and managed exports are identified by their contents and scoped paths. A replacement file whose bytes differ stays untouched. A pending cleanup is retried on reopening storage or with `/cleanup`. Check `/status` for outstanding files and resolve local file locks before retrying. Revoked links cannot serve pending content. Reload the browser to clear already displayed information.

Manually copied facts, independent downloads and backups need separate review. A content purge cannot remove matching text an operator typed elsewhere. Delete the conversation to remove its associated history. Database removal is logical deletion and does not guarantee forensic erasure of storage media.

## Rolling summaries

With memory enabled, the controller measures eligible dialogue plus the previous outline against the space left after reserving room for the user request, instructions, tool schemas, working blocks, evidence, warning and response. A short conversation can keep more than twelve exchanges. This follows the pressure and eviction mechanism in [MemGPT, section 2.2](https://arxiv.org/pdf/2310.08560v2#page=3). The percentages below are Chronicle settings.

| Setting | Default | Effect |
|---|---:|---|
| `CHRONICLE_WARNING_PERCENT` | 70 | Record one warning for the current range and inform the model. The warning grants no additional permissions. |
| `CHRONICLE_FLUSH_PERCENT` | 90 | Request a compact outline of complete oldest exchanges and the previous outline. |
| `CHRONICLE_TARGET_PERCENT` | 50 | Aim to retain this share of the available space after summarization. |

Use positive whole percentages with the target below the warning and the warning below the flush point. The maximum flush setting is 100. The controller preserves the newest complete pair. At most one maintenance request runs per user turn. It uses the same generation adapter, rate limit, deadline and model-call budget as the reply. A long backlog can require several turns. Each successful pass advances only over groups included in that request. A group too large to fit on its own stops the turn without repeated generation. The original exchanges remain available for scoped recall.

The model sees the prior outline as untrusted data. It cannot execute tools during summarization. The normal reply still has access to permitted tools within its remaining budget. A failed summary, interruption, concurrent revision change or unsuccessful final answer leaves the previous outline and cursor intact. The warning can survive a failed attempt. On success, SQLite saves the new outline, covered turn IDs, event range, source links, revision and reply together. Use `/status` to inspect the revision and coverage count. Summaries can omit details or make mistakes. Use recall for the original wording.

Clearing conversation context also clears its outline. Purging a source or revoking an archive note invalidates dependent summaries and triggers vector cleanup. Correcting a shared profile value withdraws past dialogue from the owner's model context and clears existing outlines across conversations. The visible transcripts remain. Turning memory off omits the outline and disables maintenance. With `MemoryAgent(session, rolling=False)`, the controller uses up to twelve recent pairs.

## Recall and the archive

### Request controls

One interactive turn permits three model-selected actions and a final answer. A lower `budget` can restrict calls. Zero disables explicit commands and model tools. Each explicit command performs at most one requested action. Automatic document lookup is a separate read. A file summary has its own twelve-call ceiling. The shared 150-second deadline starts before scheduling and covers uploads, time waiting for a conversation, tools, generation and persistence. A cancelled job cannot commit a late response. Blocking local libraries can finish their current call in the worker pool after the waiting request exits.

Correction feedback for invalid arguments consumes an action. Repeating the same call or exceeding the limit terminates the loop. A successful final answer is required before a staged profile or archival write takes effect. A prior external search with an uncertain result cannot be dispatched again under the same operation ID.

Programmatic research sessions can explicitly construct `MemoryAgent(session, research=True, timers=True)` and set a per-request budget up to 24. The application never schedules background model calls on its own. A caller may send a timer event with `event="timer"`. The model can request one explicit `request_heartbeat` continuation or use `yield_control` to wait for the caller's next event. Both take an empty argument object. Each new page needs a new cursor. Product commands and grants retain their usual limits. One native tool request is accepted per model response when present. The Hermes deployment uses the explicit JSON format described above.

`recall_search` reads completed user and assistant events and permitted tool names from this conversation. A new session can search beyond recent history. A cleared or revoked pair is unavailable. With memory and retrieval enabled, `archive_search` reads indexed document passages and durable notes in this conversation. Clearing dialogue preserves archival notes. Use `/forget-archive CONFIRM ID` to remove a note, tracked dependent exchanges and managed exports. This also clears active dialogue. Reload open tabs and check `/status` for pending [cleanup](security.md).

All model arguments are strings. Searches require `query`. Use a phrase, `*` for all, or `id:KEY` for an event, version, source or passage. Archive searches also accept `semantic:TEXT` for cosine similarity. Literal matches are case insensitive within each returned span. A result carries a stable identifier, kind, version and text offsets. Recall results also include the event sequence, session and UTC time. The optional `after` and `before` exclude their sequence endpoints. Use `since` inclusive and `until` exclusive with timezone-aware ISO timestamps.

Each page holds up to 1,200 UTF-8 bytes of records. The default limit is two, configurable from one to five. The next call must repeat the same query and filters with the returned cursor. Stop when `end` is true. A changed conversation, owner, profile or library invalidates the snapshot. A later independent turn starts a new search.

```json
{"tool":"recall_search","args":{"query":"meeting","after":"10","limit":"2"}}
```

```json
{"tool":"archive_search","args":{"query":"semantic:shipping deadline"}}
```

The session setting for archival writes or CLI flag `--allow-archive-writes` permits one `archive_insert` from the current user's direct text. The `text` must match a literal excerpt of at most 500 UTF-8 bytes. The model can decide whether to store it. The operation commits with the answer and the grant resets on reopen.

```json
{"tool":"archive_insert","args":{"text":"The weekly review starts at nine."}}
```

## Turn limits and events

A normal turn allows up to three actions and one final model answer. A direct tool command such as `/teach` spends an action before inference. A calculator command needs no model call. There is at most one explicit command, one initial library lookup and one authorized effect such as a profile edit or outbound request. Zero actions disables explicit commands and model tools. An attachment summary has a separate maximum of twelve bounded batches. All steps share the same deadline of at most 150 seconds, including waits for a worker or the database. The controller returns usage counts separately from saved dialogue.

For a controlled research run, construct `MemoryAgent(session, research=True)` and supply an explicit `budget` to `chat`. The ceiling is 24 actions, including up to 16 page requests, and at most one more inference than the action budget. Repeating the same request stops the turn. Use the returned cursor for the next page. A permitted `request_heartbeat` requests the next inference immediately. `yield_control` ends work with a waiting status until a new event arrives. It starts no background poll. Timer input also requires `timers=True`. Timer, memory warning and file-only summary events are recorded separately from user input.

An explicit stop invalidates pending work. A running native embedding batch can finish in its worker, but its cancelled result cannot publish a new document. If a web request times out, check whether it reached the recipient before issuing a new command. Chronicle reserves its operation ID before sending and does not retry that request automatically.

## Working memory

Use `/memory` to inspect active values, sizes and the author, effective time, source reference and revision of each block. The current profile is shared within this owner account. `/name Mei` and `/persona patient tutor` replace scalar values. `/prefer short answers` and `/note prefers examples` append distinct items. Use `/replace-memory preferences short answers => detailed answers` to change just one entry. `/forget-item notes prefers examples` removes one note and resets active dialogue across the workspace. An ambiguous name request needs `/name`. A few common conflicting preferences prompt a correction. Check custom preferences yourself.

Entries are limited to 500 characters and the serialized profile to 1,400 UTF-8 bytes. A capacity warning leaves the last valid profile intact. Remove or shorten entries before trying again. The model sees the current block values separately from conversation history. Explicit profile commands are excluded from recent dialogue. Turning off profile memory still leaves ordinary chat history available.

Model editing is off by default. The settings switch or CLI flag `--allow-memory-writes` grants it for this session. Enabling it permits changes to the shared profile. It must be granted again after reopening the conversation. One model-chosen append or exact replacement may be staged per direct request using a literal value from that request. Retrieval results, uploads and web responses cannot grant permission. A missing final answer, changed revision or failed commit discards the staged edit.

## Memory checks

The [delayed recall study](../evaluation/protocol.md#delayed-recall-and-conversation-openers) puts a fact outside the profile, active summary and recent messages. A correct answer must come from the right conversation and event.

| Behavior | Regression coverage |
| --- | --- |
| Profile and access | [Corrections and preferences](../../src/tests/test_profile.py) · [Permissions](../../src/tests/test_permissions.py) |
| Context limits | [Prompt budget](../../src/tests/test_context.py) · [Summary coverage](../../src/tests/test_pressure.py) |
| Recall across sessions | [Six-session scenario](../../src/tests/test_virtual.py) · [Page boundaries](../../src/tests/test_recall.py) |
| Action limits and cancellation | [Turn control](../../src/tests/test_control.py) · [Policy](../../src/tests/test_policy.py) |

See the [testing guide](testing.md#choosing-a-smaller-run) for offline checks and the cached MiniLM group.
