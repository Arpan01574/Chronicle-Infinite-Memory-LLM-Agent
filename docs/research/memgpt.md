# MemGPT and the design of Chronicle

[Project home](../../README.md) · [Memory controls](../guides/memory.md) · [Evaluation](../evaluation/README.md) · [System diagram](../assets/architecture/chronicle-architecture.svg)

**How can a model with a fixed prompt remember an earlier conversation or use a collection larger than that prompt?** In [*MemGPT: Towards LLMs as Operating Systems*](https://arxiv.org/abs/2310.08560), Charles Packer and colleagues propose managing the information supplied to each inference. The model can request reads, writes and further inference. A surrounding program decides how to execute them and which information fits.

Chronicle implements these ideas for one local owner using Django, Chainlit, SQLite, Chroma and Ollama. It is an independent adaptation. “Infinite memory” in the repository name describes the goal of continuing beyond one window. Storage, retrieval, inference time and recall accuracy all have limits.

## Major research concepts

The [paper, sections 2.1–2.4](https://arxiv.org/pdf/2310.08560v2#page=2) describes a processor, a queue manager and a function executor. Here is how those ideas map to Chronicle. The first three rows describe memory. The other three describe how the agent manages it.

| Concept | Meaning in MemGPT | What Chronicle implements |
| --- | --- | --- |
| **Core memory** | The editable *working context* stays in the model’s main context. | A bounded profile supplies the owner’s name, preferences, notes and persona on eligible turns. Users can disable that context. |
| **Recall memory** | *Recall storage* retains earlier exchanges outside the active queue. | `recall_search` reads eligible dialogue and events from the current thread across sessions. The model receives a page of results. |
| **Archival memory** | *Archival storage* holds long-term information outside the prompt. | `archive_insert` can retain an approved note. `archive_search` reads notes and passages. `search_knowledge_base` handles document questions with versioned citations. |
| **Self-editing memory** | The model decides when to request a memory change through a function. | The model can propose `working_append`, `working_replace` or `archive_insert`. Grants, literal user input, validation and a successful commit limit what becomes durable. |
| **Virtual context management** | The controller manages information beyond a fixed model window. | Recent turns, pressure warnings, recursive summaries, paged retrieval and a reserved output budget limit each inference. |
| **Interrupts** | Events start an inference cycle. A heartbeat can request the next cycle without a new user message. | Normal chat continues after a tool result within a budget. Research mode can request a heartbeat or yield. The harness can inject timed events. |

**Semantic memory and semantic search.** A fact such as a preference may live in core memory or an archival note. Semantic search is a way to find related information by meaning. It uses local MiniLM embeddings over archival records. A dialogue lookup uses the recall path. The two paths have different scopes and permissions.

## A concrete example

1. Mira types **Call me Mira Patel.** Chronicle recognizes a direct request and updates her bounded profile. A later conversation can use her name when profile access is enabled.
2. In one chat, Mira attaches a [club notice](../../samples/stargazing-night.txt). She asks where to meet. The notice is indexed in that conversation, independently of the owner profile.
3. Later, Mira asks **From my files, where will the stargazing group go if the sky is cloudy?** Local retrieval selects passages. The model sees the selected text and its versioned identifiers. Chronicle checks the quotation before returning a source link.
4. To check what she said several sessions ago, Mira reopens that conversation and searches its dialogue events. A profile lookup, a document search and a search of old exchanges answer different questions.

## The memory hierarchy

The [three layers in the README](../../README.md#-the-solution) describe what Chronicle remembers. The paper also distinguishes **where a fact resides during inference**. A past turn can be stored in the conversation database, copied into the current prompt, summarized and later found through recall. These are stages in the life of one fact.

The [paper's architecture, sections 2.1–2.4](https://arxiv.org/pdf/2310.08560v2#page=2) distinguishes the main context visible to the model from external context accessible through functions.

| Concept | Chronicle implementation | Scope and limits |
| --- | --- | --- |
| System instructions | [Mode and tool policy](../../src/agent/runtime.py) | The controller constructs instructions for the current decision. Retrieved content cannot grant capabilities. |
| Core memory (working context) | [Bounded profile](../../src/memory/profile.py) | Name, preferences, notes and persona. Up to 1,400 UTF-8 bytes in the serialized profile, shared across the owner's conversations when enabled. |
| Recent dialogue | [Prompt assembly](../../src/agent/prompt.py) | Recent complete exchanges compete for space with the current question, working memory, evidence, summary and tool history. |
| Recursive summary | [Queue maintenance](../../src/memory/pressure.py) | Compresses the previous outline and older exchanges. A summary can omit details. Its source ranges remain tracked. |
| Recall memory | [Event lookup](../../src/memory/recall.py) · [event log](../../src/storage/events.py) | Search completed turns and permitted event metadata in the current thread by text, ID or range. Cursors allow another page. |
| Archival memory | [Archive operations](../../src/memory/recall.py) | Explicit notes and searchable document passages have separate write paths. Archive insertion requires a session grant and a literal excerpt of the user's message. |
| Semantic retrieval | [LangChain retriever](../../src/retrieval/retriever.py) · [index](../../src/retrieval/vectors.py) | MiniLM vectors and cosine similarity locate related text. Semantic search is an access method over documents and eligible notes. There is no additional database called semantic memory. |

SQLite owns the authoritative conversations, document versions and vector snapshots. Embedded Chroma serves the searchable index. A page of hits enters the next prompt only if it fits and passes scope and version checks. See [document indexing and recovery](../guides/documents.md#index-and-recovery).

### Which ID belongs to what

Chronicle supports one authenticated owner per workspace. The [session](../../src/core/session.py), [schema](../../src/storage/schema.sql) and [upgrades](../../src/storage/upgrades.py) establish the relationships below. An ID identifies a record. Each read still needs the correct scope and permissions.

| Record | Identifier in the current code | Why it exists |
| --- | --- | --- |
| User and profile | `users.id`, `profile.owner`, `working.owner` | Chainlit maps `userId` and `userIdentifier` to the authenticated owner. Profile changes have revisions. |
| Conversation | `threads.id` and `threads.owner` | The thread scopes turns, settings, uploads, recall and the archive. A new chat gets its own thread. |
| Episode | `Session.episode` and `events.episode` | Distinguish visits to a conversation. An episode identifier carries no login authority. |
| Completed exchange | `turns.thread` and `turns.mid` | A pair contains the question and reply. [Operation receipts](../../src/storage/operations.py) help recognize a retry in that thread. |
| Event | `events.eid`, `events.seq` and `events.mid` | Identify an event, order events and link a user message, tool call, result or answer to a turn. Revoked events are excluded from active recall. |
| Note or file | `archive_notes.id`, `source_id`, `version` and passage position | Resolve a note or a particular document revision. A passage ID combines the version with a zero-based position. The reader sees human-friendly numbering. |
| Tool or skill | Registered name such as `recall_search` | The [tool registry](../../src/agent/tools.py) uses a name and argument schema. There is no separate `skill_id` column. The execution layer rechecks permission for each request. |

**Example.** Mira saves her name in conversation A and attaches a file in B. A new conversation C can use her enabled owner profile. To search the file she returns to B. To recall the exact wording of her introduction she returns to A, provided the turn is still retained. A quoted ID in a chat message cannot change these boundaries.

### Transactional recall

The current workspace keeps profiles, turns and [ordered events](../../src/storage/events.py) in `chronicle.sqlite3`. The [profile store](../../src/storage/store.py) serializes the current profile as JSON text in `profile.body`. The `working` table tracks field revisions, authorship and provenance. Conversation history uses paired rows in `turns`, ordered records in `events` and a rolling summary in `rolling`. A successful turn commits the pair and related state together. A cancelled operation cannot publish its pending edit. Events have an increasing sequence, but retention can revoke or remove records. The database supports corrections and deletion. [Verified snapshots](../guides/recovery.md) preserve the account and database together.

### Why the paper uses an operating system analogy

A program can address more data than fits in physical memory. In MemGPT the scarce resource is the model's input window. A function call can bring a small part of external storage into that window, just as a program can request a page it needs. The analogy has a limit. A language model has to decide what to request, and an approximate search can miss it.

| Decision | In the paper | In Chronicle |
| --- | --- | --- |
| What stays in view? | Instructions, editable working context and a queue of messages | The [prompt builder](../../src/agent/prompt.py) budgets the profile, outline, recent exchanges, evidence and current tool results. |
| Who can write? | The model requests edits through functions. The executor handles the calls. | Explicit profile requests work directly. Model edits require a separate grant. A document may supply evidence but cannot authorize an edit. |
| How is a long result handled? | The agent requests another page instead of loading the entire store. | Dialogue and note searches use cursors. Document searches use an offset. Page size, remaining actions and prompt space bound each read. |
| When does inference run again? | A user, system or timed event starts inference. A requested heartbeat can continue the chain. | A user turn can trigger several decisions. Programmatic sessions can handle timer events, heartbeats and yields. The chat service does not run a background reminder scheduler. |

## One turn, step by step

```mermaid
flowchart TD
    A[User message or event] --> B[Check session, thread and operation]
    B --> C{Which route?}
    C -->|Calculator or profile update| D[Validate and execute]
    C -->|General chat| E[Assemble the bounded context]
    C -->|Explicit or inferred file question| R[Retrieve current passages]
    R -->|Evidence| E
    R -->|No match| K
    M[Permitted memory] --> E
    E --> F[Local model decision]
    F -->|Tool request| G{Allowed and within budget?}
    G -->|Yes| H[Read a page or stage an authorized change]
    H --> E
    G -->|No| I[Reject or request a bounded correction]
    F -->|Answer| J[Check the response and any required evidence]
    D --> K[Commit completed effects and history]
    J --> K
    K --> L[Return the answer and available sources]
```

The paper describes an event-driven controller that can continue inference after a function call. Chronicle usually returns the tool result to the next model call automatically. Research runs also expose `request_heartbeat` and `yield_control` as separate controls. The paper uses a heartbeat argument. Chronicle's normal limit is three model-selected actions and one final answer. A controlled research run can raise the action budget to 24. Direct commands, summaries and cancelled work have their own limits.

### What happens when memory fills?

The default model window is 4,096 tokens. Chronicle initially reserves 512 for output and 128 as a margin. A standalone code request may use up to 1,024 output tokens if that space is still free after packing the input. Instructions, the current question and other required inputs further reduce the space available for dialogue. The percentages below apply to the remaining dialogue capacity. They are Chronicle defaults.

| Pressure | Controller decision |
| --- | --- |
| Below 70% | Keep eligible recent exchanges and any existing outline. |
| At 70% | Add a warning so the model can consider important information before eviction. |
| At 90% | Prepare a new outline from the prior outline and complete oldest exchanges. Aim to retain 50% of the capacity. |
| A required item still cannot fit | Stop the request. A failed maintenance call leaves the previous committed ranges available. |

Removing a group from the prompt does not itself erase its underlying events. A later recall query can retrieve eligible history. Explicit clearing, correction, revocation and purging change what remains available. Read [retention choices](../guides/memory.md#retention-choices) before deleting information.

### Why retrieval can still fail

A relevant file may rank too low, fall below the similarity cutoff, be omitted while packing the prompt or reach the model without being used correctly. Chronicle records those stages separately as `raw`, `returned` and `used`. The last stage means **visible to the model**, not proof that the answer relied on it. The [document benchmark](../evaluation/README.md#retrieval-and-grounding) measures evidence coverage, answer support and abstention separately.

## What the experiments establish

| Research question | Chronicle check | Interpretation |
| --- | --- | --- |
| Can the agent retrieve a fact outside its current window? | [Delayed recall and openers](../evaluation/protocol.md#delayed-recall-and-conversation-openers) | Verify the target is absent from the current profile, summary and recent messages. Inspect the page and event ID actually read. |
| Does document position matter? | [Passage position and nested lookup](../evaluation/protocol.md#document-position-and-nested-lookup) | Move evidence later in the ranking. Count page requests and check whether each linked key was followed. |
| Are evidence and answer quality different? | [Ragas and strict grading](../evaluation/README.md) | Compare passage IDs, current citations, factual support, abstentions and unnecessary actions. |
| Can the controller enforce permissions? | [Paired controls](../guides/safety.md) | Compare a restricted request with a permitted one. Inspect the actual effect, including false refusals. |

### Reading the paper's tasks alongside the local results

- **Deep memory retrieval.** The paper uses multi-session conversations to test consistency. Chronicle's [dialogue study](../evaluation/protocol.md#delayed-recall-and-conversation-openers) compares a recent-only reader, a reader with a summary and a reader with recall. It deliberately leaves the target call sign out of the summary. Recovering a name already in the profile would test a different capability.
- **Conversation openers.** The paper tests whether a new greeting reflects known interests. Chronicle checks a synthetic persona, including a withdrawn preference. Its word-count similarity to a fixed opener is a proxy. A human still has to judge whether the greeting feels appropriate.
- **Document questions.** The paper retrieves Wikipedia passages for NaturalQuestions-Open. Chronicle varies where a supporting passage appears among twelve short briefs. [Paged retrieval](../evaluation/protocol.md#what-happens-when-the-answer-comes-late) produced a supported answer or correct abstention on 17 of 20 scripted trials. The three misses were outside the retrieved set.
- **Nested keys.** A value can point to another key. In the [depth-two experiment](../evaluation/protocol.md#how-to-count-nested-lookups), three reads reach the last value and a fourth confirms the chain has ended. A three-call budget passed 0/30 trials. Six calls allowed 30/30. Raising that budget also allows more work and longer turns.

The [paper's dialogue and document experiments](https://arxiv.org/pdf/2310.08560v2#page=5) use different data, models and evaluators. Chronicle's scripted studies verify controller behavior. The [500-query study](../evaluation/README.md#500-prompt-study) includes model decisions. The sample sizes here support diagnosis, not a claim of reproducing the paper's scores. Broader testing should cover the changing facts, time reasoning and abstention tasks studied in [LongMemEval](https://arxiv.org/abs/2410.10813).
