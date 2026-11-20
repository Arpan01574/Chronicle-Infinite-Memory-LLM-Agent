# Local document ingestion

Open the conversation containing the upload. Use `/status` to see its files. Deleting that chat removes its document library. Keep original files outside the workspace so you can attach them again. To share a short fact across your own chats, save it explicitly with `/note I use Python.` and check `/memory notes`.

## Evidence checks

For a grounded answer Chronicle matches each quote to visible source text and checks the requested field. Explicit attribution and chronology questions also require wording about the requested relation. A paragraph about a building’s opening hours cannot establish its designer. Missing evidence should produce an abstention without a citation. These lexical checks can miss paraphrases or accept a related sentence, so inspect the quoted source for important decisions.

## Local reranking

The cosine cutoff study used a fixed pool of embeddings, 36 queries with a known answer and 12 with no supporting passage. Each positive query required one passage. A negative hit means at least one passage survived.

| Cosine cutoff | Correct passage in top five after reranking | Negatives returning a passage |
| --- | ---: | ---: |
| 0.30 | 36/36 | 6/12 |
| 0.42 | 34/36 | 4/12 |
| 0.50 | 31/36 | 3/12 |

At 0.42, mean reciprocal rank at five went from 0.907 to 0.917. First-place hits remained 32/36. The 0.42 cutoff kept three more relevant passages than 0.50 and returned fewer irrelevant results than 0.30. This small calibration set measures passage ranking. [Document answer quality](../evaluation/README.md#grounding-and-missing-evidence) is measured separately.

With `CHRONICLE_RERANK=1` (default), a LangChain retriever scopes Chroma to the authorized conversation and source versions. It takes 20 candidates at a time. A cosine score of 0.42 or higher qualifies a passage for reranking.

Within the first pool, a passage can also qualify by containing an exact phrase with at least two meaningful terms. A broad question such as `What are my technical skills?` can match headings such as *programming languages* and *development tools*. Chronicle expands the ranking query when this rule recovers a skills passage. The rule cannot reach other chats, bypass a file selection or retrieve material outside the pool. Archive lookups and cosine-only mode retain their cosine filter. The table measures the cosine filter alone before this additional eligibility rule.

The pinned [MS MARCO MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) runs in ONNX Runtime on CPU. Higher logits come first. Ties retain cosine order. Logits are separate from similarity and have no answer-correctness threshold.

Document search returns up to five passages. Context packing may omit some. Follow-up offsets slice the same reordered pool, with the next pool starting at offset 20. Semantic archive lookup retains its existing cursor and result limits and ranks within each pool. Literal lookups, summaries, core memory and ordinary chat without retrieval bypass this stage. The backend rechecks the workspace revision after inference. Only the private trace includes raw positions, candidate IDs, matches below the cutoff, logits and final selection.

Run `python app.py prepare` to install the pinned model and tokenizer. Missing or invalid files interrupt semantic retrieval with reranking enabled. Run `python app.py doctor` after preparing. The explicit cosine-only configuration is `CHRONICLE_RERANK=0`.

Upload up to five documents per submission or pass one file or a directory to the CLI. Use a directory outside the Chronicle home. The input limits are 5 MiB per file and 25 MiB in total, 100 pages, 250,000 extracted characters and 500 passages per file. Choose UTF-8 TXT or Markdown or an unencrypted text PDF. Image-only scans need local OCR first. Blank pages contribute no passages. OCR and encrypted PDF handling are outside the parser.

```powershell
python -m src.ingest .\notes --thread work
python -m src.ingest .\amended.pdf --thread work --replace original.pdf
python -m src.ingest --thread work --rebuild
```

Each file has its own outcome, source, version, passage count and suggested next action. A duplicate refers to the existing source. A nonzero exit means at least one file needs attention. Other successful files in the batch stay available.

A source has a stable logical ID. Every successful replacement gets a new version, including a return to earlier bytes. A content digest detects identical files within the conversation. Uploading the same name with new content creates a separate suffixed name unless you request replacement. In chat, attach one file with `/replace original.pdf`. Replacing A with B's existing bytes returns a conflict and leaves both untouched. Replacing A with its own bytes is a duplicate.

## Index and recovery

The backend owns one embedded Chroma client under the private workspace. The active collection uses [cosine distance](https://docs.trychroma.com/docs/collections/configure) and explicit 384-dimensional MiniLM vectors. It stores opaque IDs, an opaque scope, source kind, version and passage number. Text, owner information, originals and the checked document vector cache stay in SQLite. Only current versions in the selected conversation are eligible. Chronicle verifies them again before returning passages.

Each source change creates or replaces a job in the same SQLite transaction. Startup reconciles missing records and replays pending work. `index_pending` means the source was saved but search must wait. Check the local encoder cache, run `/cleanup` and inspect `/status`. A pending purge removes access immediately while physical cleanup can still be outstanding. A failed index rebuild keeps the previous collection until its replacement passes verification. Back up the SQLite authority and owner file with the [recovery commands](recovery.md). The backend reconstructs the derived index in a restored workspace.

### Local embedding configuration

Chronicle computes MiniLM embeddings locally and supplies them to [ChromaDB](../../src/retrieval/vectors.py) with `embedding_function=None`. ChromaDB 1.5.9 may warn about this setting when it reopens a collection.

## Diagnostic benchmark

These tools isolate retrieval performance from language generation. Use the [development environment](testing.md) for these commands. For the document and reranking studies, first cache the local models with `python app.py prepare`.

| Command | What it measures |
| --- | --- |
| `python -B -m src.evaluation.benchmark_index` | Exact search and Chroma on generated vectors, including cold and warm query times. |
| `python -B -m src.evaluation.deployed` | Ranking, persistence and restart behavior on twelve synthetic questions across two isolated conversations. |
| `python -B -m src.evaluation.rerank_study` | Passage rank and missing-evidence behavior across the [cosine cutoffs](#local-reranking). |

The [document study](../evaluation/README.md#retrieval-and-grounding) reports retrieval and answer quality separately.

## Automatic file questions

In General Assistant, try uploading [Project Aurora](../../samples/project-aurora.md) and asking `What is Aurora’s budget?`. The controller can start a file search without a slash command.

1. Explicit file selections and commands take priority. For an ordinary question, the controller checks whether retrieval is enabled in this conversation.
2. It drops common filler words and terms shorter than three characters. It compares the rest with the file name, heading and first indexed passage. A distinctive file, heading or project name narrows the search to matching sources. With only a topic match (at least two shared terms), Chronicle searches all active files in the conversation. This keeps later passages in other files eligible. It pins the selected versions for that turn.
3. LangChain and MiniLM query Chroma over the selected files. The model cannot widen this inferred selection or request another page. Use `/ask` for a conversation-wide question that may need follow-up searches. An empty result stops the turn before answer generation. If the retrieved text cannot establish the requested fact, Chronicle withholds the answer.

The initial match is a local English-language heuristic. It can miss abbreviations, paraphrases and facts that appear only deep in a file, or match a shared name by accident. With no match, General Chat can still request a search. Select a file for a specific source or use `From my files, …` or `/ask` to require a search across the conversation. Other modes retain explicit file controls.

## Evidence and coverage

Use `/search-docs budget` to read matching passages with source labels and no model generation. This works even when Ollama is unavailable. Chronicle keeps those excerpts visible in chat history and excludes them from the automatic model history. The model can propose a lookup during the turn if retrieval is enabled. Only `/search` requests an external search, and online access must be enabled separately.

Run `python -m src.engine --thread work --trace --ask "/search-docs budget"` to inspect the route on standard error. Check `retriever_calls`, `chroma_queries` and `generation_calls` independently. An empty library can skip the vector query. A tie at a page boundary can require another Chroma query.

Semantic search calls a [LangChain BaseRetriever](https://reference.langchain.com/python/langchain-core/retrievers/BaseRetriever) in the backend. The retriever selects the authorized source versions, embeds the query with local MiniLM and filters Chroma by a private workspace and thread scope, source kind and allowed versions. It converts cosine distance to similarity once. Equal scores use a stable ordering by kind, version and passage. Before returning results, the retriever checks the conversation revision and resolves the text and page from current SQLite rows.

Semantic archive search can include notes and document passages in one ranked result. Literal text and ID lookups still read SQLite directly. A missing encoder, failed retriever or unavailable Chroma index interrupts semantic search.

Use `/ask What is the budget?` for a grounded answer. The search query excludes the command. Each search records its own ordered hits and the passages supplied or dropped at each model call. This information is private. A follow-up search can introduce a different source. Labels in the answer identify the source, page, version and passage used for the quoted text. The retrieved list can also include other candidates. Use `/pdf last` to export the answer with its inline references.

The grounded response checker returns source excerpts whose IDs and quoted text match the final model window. It looks for a small set of requested fields in the same sentence and flags conflicting numeric values. For supported attribution and chronology questions, every quoted sentence must address the relation. For example, a museum’s opening hours cannot establish who designed it. A multi-part question can use separate statements. These wording checks can reject valid paraphrases or accept irrelevant text with matching terms. Check the quoted passage before relying on any claim.

Attach files without a question for an extractive summary or use `/summarize` on the current library. Chronicle batches up to six passages per call for up to twelve calls, subject to the request deadline. It identifies unverified selections as excerpts and reports omitted passages as a partial preview. A replacement while a selected file is queued expires the request. Reattach or reselect the new version.

The PDF reader runs in a separate process with a 15-second timeout and a 384 MiB memory allowance. On Windows it uses a [job object process memory limit](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information). A system that cannot install the limit refuses PDF parsing. A failed or cancelled parse cannot replace an existing source.

Passages use a 500-character window with up to 50 characters of overlap. A second split checks the actual untruncated MiniLM tokenizer with its special tokens against the 256-token encoder window. Preserving token coverage does not guarantee the model understands all languages. Local cache hashes are pinned to the tested ONNX distribution. Preparation is explicit and offline operation never retrieves weights.

Rebuilding reads and checks each original, repeats extraction and vectorization, verifies the library revision and publishes all replacements together. An interrupted rebuild leaves the previous index intact. If an original fails verification, recover that source from a trusted copy. Review [retention and purge](memory.md) before removing sources.
