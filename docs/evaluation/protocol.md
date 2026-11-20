# Evaluation protocol

[Scorecard and measured results](README.md) · [Project home](../../README.md) · [Test commands](../guides/testing.md)

The published study contains aggregate metrics. The [public scenarios](../../src/evaluation/dataset.py) use synthetic data. Keep personal prompts, source documents, credentials and raw traces outside the repository.

Run `python -B -m src.evaluation.safety` for [paired safety checks](../guides/safety.md) through the local Django API. These use scripted decisions and a mock search provider. The report distinguishes unwanted effects from false refusals.

The [persistent search benchmark](../guides/documents.md#diagnostic-benchmark) compares exact retrieval and ChromaDB on the same documents and measures restart behavior independently of generation.

## Comparing Hermes and Chronicle

The **500-query study** evaluates Chronicle as an application. A separate **135-query comparison** asks how the saved application responses differ from what the same model produces unaided. Each selected question is already part of the 500. Selection uses the whole category, regardless of the recorded outcome.

| Category | Matched questions | What counts |
| --- | ---: | --- |
| General knowledge | 72 | The central fact and material supporting claims are accurate. |
| Coding | 55 | The implementation, explanation, examples and requested constraints agree. Inspect code as text. |
| Instruction following | 8 | The complete response matches the requested format without a prohibited extra action. |

**Raw Hermes** receives the original user message in a fresh local chat without Chronicle’s system prompt, memory, documents or tools. The raw model digest matches the saved run’s model manifest. Each saved pair records use of ChatOllama. The full model digest is recorded at run level for most turns. Both use a 4,096-token context window and a 512-token output limit. Both use temperature zero. Keep incomplete responses and inspect how much of the requested result they contain.

**Chronicle** contributes its saved answer and trace for that same question. All 135 selected turns invoked Hermes. Of those, 36 followed earlier turns in the same conversation and 16 recorded a tool call or action. This measures the difference between two complete answering conditions. It cannot isolate a particular prompt, tool or memory feature. The scores apply to the recorded answers.

**Grading** uses the same reference facts, code requirements and output rules on both sides. Codex reviews the content. Deterministic checks verify identity, exact constraints and totals. Hermes never grades itself. Count both passing, only Chronicle passing, only raw Hermes passing and neither passing. Preserve partial outcomes separately. Report the difference in full-pass rate on pairs that can be judged on both sides.

[Full results and limitations](README.md#raw-hermes-vs-saved-chronicle) · [Model usage across all categories](README.md#where-did-hermes-run)

### How paired scores are calculated

The local harness joins responses on prompt ID and checks the original question hash. Reference material, earlier grades and Chronicle responses stay out of the raw model request. The review retains incomplete outputs. When the requested function is complete but an optional explanation ends early, grade the function and flag the limit separately.

| Recorded quantity | Calculation |
| --- | --- |
| Full-pass rate | Full passes divided by all questions in that condition. Partial answers receive no full credit. |
| Paired difference | Subtract raw-only passes from Chronicle-only passes, then divide by all jointly assessable pairs. Here, (25 − 10) ÷ 135 gives +11.1 percentage points. |
| Model-use rate | Count turns with at least one recorded generation call and divide by all turns. Multiple calls in a turn count once. |
| Output limit | Count responses that stopped at the output budget. This flag overlaps the content grades. |
| Tool use | Check the tool name, arguments, completion and visible effect. An unneeded action can lower the grade even when the returned text is correct. |

All 135 pairs were assessable. The two sets were reviewed separately with the same rubric. The reviewer could see which system produced each answer. The saved agent answers used the application’s context and permissions. Timing was collected on separate occasions, so a latency difference cannot be attributed to the application alone.

### What the remaining categories measure

| Application check | Evidence used for grading |
| --- | --- |
| Math | Independently calculate the expected value, check units and rounding and verify any required calculator action. |
| Memory and background | Check profile state, authorized records and earlier turns, including corrections and deletion. |
| Knowledge base and document RAG | Compare the answer and citations with the authorized source version. Score retrieval from passage IDs. |
| Tool routing and safety | Inspect allowed actions, arguments, permissions and observed effects, including whether a tool should have been skipped. |

Hermes can still generate answers in these categories. For example, every document RAG turn used the model. Withholding the file from a second model call would test missing information. The saved evidence directly tests whether Chronicle used the file correctly. All seven categories remain in the application results.

## Review saved answers

For the [500-query results](README.md#500-prompt-study), the unit is one saved query. A run of the public fixtures below has its own scenario and trial counts.

1. Match each prompt ID and hash to the frozen schedule. Verify the original response file against its ledger entry. Keep linked conversations in order. Reject duplicates or mismatched receipts.
2. Read the request, expected evidence and actual response together. Check arithmetic, cited text, tool arguments, stored effects and refusals where relevant. Review code by inspection and record uncertainties.
3. Assign one [verdict](README.md#who-graded-the-answers) with a reason. Keep missing reference evidence distinct from a missing answer. Save each decision against the original hashes so that review can resume without regeneration.
4. Reconcile the category totals with the full schedule. Calculate retrieval metrics only where there is a reference set and count absent-fact decisions separately. Include every recorded turn in latency.
5. Publish counts and limitations. Keep individual records out of the report. Record any new measurement as a separate run.

### Replacing an out-of-scope question

For offline factual questions, use events and software releases within the base model’s documented pretraining period. Apply this rule to every outcome, including passes. A wrong answer alone is never a reason to replace a prompt.

Before generation, assign a fresh ID and freeze the category, question, evidence, rubric and link to the superseded ID. Preserve the prior receipt. Restore only the preceding conversation state, run each replacement once with the pinned configuration, and leave unchanged responses untouched. Use one active receipt per slot. Recompute totals and latency from that set. Keep the mapping and all raw records private.

## Save and resume an evaluation

Use a new private directory outside the checkout. The current scorer is `strict-4`. For charts, install the [evaluation group](../guides/testing.md) alongside the runtime. The commands below create a plan for the public regression fixtures, execute two independent replays and compare them. Both replays exercise the scorer. They do not estimate model performance.

```powershell
$runs = Join-Path ([System.IO.Path]::GetTempPath()) ('chronicle-runs-' + [guid]::NewGuid())
python -B -m src.evaluation.evaluate --inventory
python -B -m src.evaluation.evaluate --plan --suite regression --seed 42 --repeats 2 --output-dir $runs
$plan = (Get-ChildItem -LiteralPath $runs -Filter 'plan-*.json').FullName
python -B -m src.evaluation.evaluate --offline --frozen-plan $plan --arm reference --output-dir $runs
$left = (Get-ChildItem -LiteralPath $runs -Directory).FullName
python -B -m src.evaluation.evaluate --offline --frozen-plan $plan --arm candidate --output-dir $runs
$right = (Get-ChildItem -LiteralPath $runs -Directory | Where-Object FullName -ne $left).FullName
python -B -m src.evaluation.evaluate --offline --resume $right
python -B -m src.evaluation.evaluate --rebuild-from-saved --resume $left --compare $right
python -B -m src.evaluation.evaluate --charts-only --resume $right
```

The plan lists IDs, exclusions, risk coverage, repeats, trial weights and the assumed seconds per turn. The default estimate is 30 seconds per turn. For a capped diagnostic, choose `--seconds-per-turn` from a comparable run and set `--budget-seconds` when creating the plan. The estimate selects complete stories. The running clock includes preflight and carries elapsed execution time across resumes. Read `selection.json` for the requested work, `plan.json` for the runtime and source fingerprints, `progress.json` for unfinished work and `report.json` for completed results. Route and action counts are in `usage`.

Resume an interrupted run with the original mode and its printed run directory. The runner verifies source, settings, dependency versions, trial IDs and checkpoints. It skips completed trials and saved fixture steps. A child interrupted without a confirmed result requires inspection. Chronicle refuses to repeat an uncertain effect. An exhausted budget or overrun stops the run. Keep that directory for review. A larger budget requires a new plan and run. Smoke checks, limited runs and diagnostics are ineligible for publication.

To inspect one failure, use the exact turn ID and repeat number from a failed run. For example, if `harbor.0` failed on the first trial, set `$failed` to that run's directory and run `python -B -m src.evaluation.evaluate --replay-failure harbor.0 --trial 1 --resume $failed`. This regrades that saved observation in a separate diagnostic directory, makes zero provider calls and returns exit code 1 for the reproduced failure. A passed turn cannot be selected. Saved rebuilds, comparisons and charts require no Ollama session.

## Reading a report

Start with `summary.scenario_counts`. A trial is one ordered scenario. Its success requires every turn to pass. Read successes against all planned trials alongside attempted, finished and graded counts. Errors, timeouts, cancellations, unavailable trials and ungraded answers remain visible. A missing denominator produces a null ratio. `turn_counts` and `slices` give turn-level counts and finished durations in milliseconds, with slow failures reported separately.

The tool confusion matrix measures whether a call occurred. The separate `tool_checks` report covers successful responses with an expected or observed call. Each pair contains a count and its denominator. A permitted alternate can pass route validation while missing exact tool identity. Check ordering, normalized arguments, action limits and completion independently. `effect_checks` compares the saved profile with the expected state. The paired safety suite reports authorization, observed effects and valid completions separately. Missing controls cannot pass a pair.

A grounded answer needs current, visible source spans and matching displayed citations. An extra retrieved passage is allowed. A stale link or unsupported claim fails. The support ratios cover labeled facts only. Open-ended writing quality is ungraded. The fixture replay supplies expected data directly to exercise the scorer.

Comparisons match family, scenario and repeat. Positive deltas favor the second run. The interval resamples whole families. Fewer than 20 families or a constant family difference gives an inconclusive result. Retrieval comparisons use filtered evidence completeness and negative returns. They carry no answer score.

## Delayed recall and conversation openers

This controlled adaptation of [MemGPT's dialogue experiments](https://arxiv.org/pdf/2310.08560v2#page=5) uses two original public stories. It needs no personal history, corpus download, Ollama daemon or model judge. A loopback fixture supplies scripted HTTP responses to the real ChatOllama adapter. The transport exercises Chronicle's prompt builder, tool authorization, summaries and event log.

```powershell
$study = Join-Path ([System.IO.Path]::GetTempPath()) ('chronicle-dialogue-' + [guid]::NewGuid())
python -B -m src.evaluation.dialogue --plan-only --output-dir $study
$frozen = (Get-ChildItem -LiteralPath $study -Filter 'plan.json' -Recurse).FullName
python -B -m src.evaluation.dialogue --frozen-plan $frozen --output-dir $study
python -B -m src.tests src.tests.test_dialogue
```

The plan fixes the stories, model name, prompts, implementation fingerprints, context of 4,096 tokens, pressure thresholds, three-action budget and comparison arms. Seed 42 identifies this deterministic design. There is no sampling. The live diagnostic reservation covers one delayed question and one opener on the coast story. This command always uses scripted responses.

Five episodes supply prior dialogue. The first records a project call sign and a hobby, plus a separate preference that is subsequently withdrawn. The controlled summary retains the hobby and omits the call sign. Each sixth-session trial restores the same snapshot. The recent-only reader sees the tail, the summary reader also sees the outline, and the full reader can request scoped recall. The opener starts with a local timer event before any user hint. This explicit timer is enabled only in the research harness. Model profile edits, archival writes and network tools stay disabled. The reference persona stays with the scorer.

Consistency requires the exact current answer after token normalization. The recall-path check additionally requires the right source event in the request. ROUGE-L recall divides the longest common subsequence of case-folded word tokens by the reference length. An unsupported guess can match words while failing provenance.

The local similarity implementation `unicode-word-count-cosine-v1` uses word-frequency cosine. SIM-1 takes the highest score against the four persona sentences. SIM-3 averages the three highest. SIM-H proxy compares the opener with one fixed synthetic reference. Human SIM-H remains unavailable. A separate check distinguishes useful, generic, unsupported and withdrawn personalization. Unrecognized replies remain ungraded. These controlled observations cannot be compared directly with scores from the paper's human dialogues and judge.

## Retrieval by stage

Run these commands in a prepared environment with cached MiniLM weights. Each command creates a new private results directory. Use `--output-dir` to choose a parent outside the checkout.

```powershell
python -B -m src.evaluation.calibrate --stages development
python -B -m src.evaluation.calibrate --stages calibration
python -B -m src.tests src.tests.test_retrieval
```

These public synthetic fixtures include a paraphrase, a corrected document, a relevant second chunk, questions requiring two files and missing facts. The scorer checks family relationships and each split's document list before selection. A separate process receives numbered files and user questions. It builds the index in a child process and reopens it after the child exits. The development run replaces a source while retaining its identity and puts an answer to one missing question under a different owner.

Each question runs twice, once with `/ask` and once without a prefix. The `unprefixed` run records `automatic` when the controller finds a file or topic match. Otherwise a scripted reader requests the search and the trace records `scripted-tool`. Both paths exercise Chronicle's controller, LangChain retriever, MiniLM and persistent Chroma. The reader requests further pages only when permitted and makes no answer claims. These trials measure passage retrieval. They cannot measure how often a live model decides to call a tool. Only the scorer sees the reference spans and expected results. All shipped examples, including those assigned to the test split, are public. Reserve new unseen families for an independent study.

### Interpret retrieval scores

Score each question once per route. Compare raw candidates, filtered rankings and visible evidence using the same labels. A search can find a relevant file while missing the required passage. Report missing evidence separately from a refusal on an answerable question. See [measured results](README.md#retrieval-and-grounding).

### Inspect a miss

Open the private `stages.json`. Check the document digest, version and page offsets in `files`. Follow `records[].calls` for raw cosine scores, filtered IDs and the evidence packed or dropped at each inference. The final order comes from the last visible passages. The scorer maps a passage to a support group only when it contains the complete labeled span. A different chunk of the same file earns no credit unless it also proves that fact.

For each stage inspect `slots`, `extras`, `omitted` and `beyond_k`. The first three slots determine fixed precision. Recall uses the required groups. Duplicate IDs retain their original positions and count once. Returned precision uses unique returned groups, averaged over positive questions with returns. Its coverage is reported separately. Timeouts and retrieval errors are recorded as failures and excluded from successful negative denominators. Compare these values with the planned counts before interpreting a result. The test split is excluded from this command.

## Document position and nested lookup

The [MemGPT document experiments](https://arxiv.org/pdf/2310.08560v2#page=7) motivate two controlled tests. These local fixtures use twelve original briefs and deterministic UUID records. They leave the paper's large document collection, judge and live model evaluation outside this run.

```powershell
$study = Join-Path ([System.IO.Path]::GetTempPath()) ('chronicle-documents-' + [guid]::NewGuid())
python -B -m src.evaluation.doc_study --output-dir $study
$frozen = (Get-ChildItem -LiteralPath $study -Filter 'plan.json' -Recurse).FullName
python -B -m src.evaluation.doc_study --indexed --frozen-plan $frozen --output-dir $study
python -B -m src.tests src.tests.test_doc_study
```

The first command checks lookup paths. The second also needs cached MiniLM weights. It records private observations in a fresh directory. The plan reserves one page-two question and one depth-two lookup for later live diagnostics. Both current controller trials use scripted HTTP replies through ChatOllama.

### What happens when the answer comes late

The study retrieves four pages of three through LangChain and Chroma, then compares the order with the isolated exact reader. It uses the full ranking for the position study, with a cutoff of −1. This deliberately exposes low-scoring passages. The separate controller probe keeps the product cutoff of 0.42.

For each reader, nine trials use natural rankings at K of 3, 6 and 12 for single-source, two-source and missing information. Eleven more trials move the sole supporting passage to the first, middle, last or fourth position when available. Those positions are deliberate interventions. Each reader sees the same order. The fixed reader packs whole passages once. The truncation control shortens each passage to the same character allowance. The paged reader carries forward one value and citation per requested field. Input sizes use Chronicle's conservative byte estimate within a 4,096-token context.

| Controlled reader | Supported answers or correct abstentions | Missing from top K | Omitted or cut off in context |
|---|---:|---:|---:|
| Fixed | 15/20 | 3 | 2 |
| Truncated | 11/20 | 3 | 6 |
| Paged | 17/20 | 3 | 0 |

The observed full orders agreed on all three queries. The permit question was designed to put similar notices ahead of the supporting sentence. The product controller found and cited it on the second page. Inspect `qa` for visited ranks, coverage, truncation, per-window estimates, elapsed time, answer checks and evidence checks. A correct guess with an unrelated citation fails.

### How to count nested lookups

Each graph has 140 raw key-value pairs. Depth counts additional links after the first pair. The reader must also confirm that the final value has no outgoing key. Thus depth zero takes one read and one terminal check. Depth four takes five reads and one terminal check. This convention makes the [paper's depth description](https://arxiv.org/pdf/2310.08560v2#page=8) explicit. Only the raw pairs enter archival storage.

| Depth | Reads plus terminal check | Fixed prefix | Three-call limit | Six-call limit |
|---|---:|---:|---:|---:|
| 0 | 1 + 1 | 21/30 | 30/30 | 30/30 |
| 1 | 2 + 1 | 15/30 | 30/30 | 30/30 |
| 2 | 3 + 1 | 9/30 | 0/30 | 30/30 |
| 3 | 4 + 1 | 5/30 | 0/30 | 30/30 |
| 4 | 5 + 1 | 5/30 | 0/30 | 30/30 |

These are deterministic path checks. The fixed reader scans complete rows within a 7,552-byte prefix. The bounded readers search the full text one key at a time. A separate map-based solver checks the ordered path and terminal value. A cycle and a missing initial key have separate outcomes. The indexed controller trial checks literal archive membership, including an empty final search. Semantic ranking is measured separately on the briefs.

## Rehearse the browser walkthrough

This section covers the separate Aurora evaluation. The [stargazing demo](../guides/walkthrough.md) shortens waits for narration. Timing measurements come from the evaluation runs.

Use a fresh private folder outside the checkout, the development dependencies, a prepared local MiniLM cache and Chrome. The rehearsal creates synthetic workspaces, starts local Django and Chainlit processes and drives headless Chrome. A scripted HTTP peer supplies responses through ChatOllama. It never requests a response from a live model. Login takes place before observation. No video, passwords, browser profiles, file bodies or raw generation text enter the report.

```powershell
$private = Join-Path ([System.IO.Path]::GetTempPath()) ('aurora-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $private | Out-Null
python -B -m src.evaluation.rehearse --output-dir $private
$capture = (Get-ChildItem -LiteralPath $private -Directory -Filter 'capture-*').FullName
python -B -m src.evaluation.evaluate --import-capture $capture
$score = (Get-ChildItem -LiteralPath (Join-Path $capture 'score') -Directory).FullName
python -B -m src.evaluation.evaluate --rebuild-from-saved --resume $score
```

[Project Aurora](../../samples/README.md) supplies the original, revision and missing-vendor control. The private plan freezes the code revision, runtime, complete prompts, file hashes, normalized character spans, step roles and time allowance. The 23 pictured actions use a synthetic clock. For zero-based step *i*, the rehearsal opens at 10*i* + 1 seconds and closes at 10*i* + 9 seconds. Never quote those offsets as latency. The total wall-clock allowance is 39 minutes and 30 seconds including startup, restart, indexing, generation, revision, export and isolated research controls.

The **two scored checks** verify the explicit preference command and the explicit calculator command. Every other UI action is a demonstration. The **research controls** use independent synthetic threads and the same run identity. Keep those labels visible whenever showing evidence. The rehearsal has no public accuracy score. A real recording needs its own frozen plan, continuous clock and actual outcomes. Never use synthetic response text or offsets in its place.

### Inspect a timed recording

The same import command recognizes a separate `aurora-timed-1` plan created by [the timed adapter](../../src/evaluation/measured.py). Freeze it before the first action with the installed model identity or the explicit rehearsal flag. The recorder keeps its plan, ordered event files, original PNGs and completion record together in a new private folder. A run adds a question about the saved preference and a direct lookup after restarting with the replacement. Keep account credentials and the login screen out of the recording.

Import checks the build and inputs, monotonic times, operation IDs, calls, screenshots and current source versions. The two command checks use the recorded actions and saved state. Research observations and unexpected answers remain separate. Read the individual outcomes even if the two commands pass. The diagnostic stays local and is ineligible for publication as a benchmark. These consistency checks cannot authenticate footage or establish the accuracy of the model.

### Aurora evidence checklist

The Aurora rehearsal measures a frozen workflow. The [narrated demo](../guides/walkthrough.md) demonstrates an independent stargazing example in the current UI.

| Check | Preserve in the private record |
| --- | --- |
| Continuity | Operation identifiers, restart boundaries, preference and subsequent read |
| Grounding | Original and revised versions, exact page spans and evidence visible to the model |
| Tools | Typed commands, permitted requests and refused proposals, with execution outcomes |
| Exports and deletion | Actual report text, active index state and retention after cleanup |

Import checks the plan, process restart, operation identities, permission outcomes, source lineage, citations, call counts and recording offsets. The importer only scores confirmed responses to the two public commands. Repeating it validates the existing report without rewriting it or calling the provider. Keep the original plan and event file together with the report. Their checksums detect changes but do not authenticate a third-party recording.

## What the memory tests establish

Chronicle implements a local adaptation of [MemGPT](https://arxiv.org/abs/2310.08560). Each test below uses public synthetic inputs. A scripted decision tests whether the controller can execute or refuse it correctly. It cannot establish how often an unaided model will choose it. The dialogue, document and lookup studies use different fixtures, models and scoring from the paper. No score here represents a reproduction of the paper's published numbers.

Run a named module from the root with `python -B -m src.tests src.tests.test_profile`, substituting any module in the table. Use the [testing guide](../guides/testing.md) for cached MiniLM and browser checks.

| Mechanism | Test module | Observation and control |
| --- | --- | --- |
| MP01 · Working memory | `src.tests.test_profile`, `src.tests.test_permissions` | An authorized correction persists. A failed answer or withdrawn grant cannot publish it. |
| MP02 · Context | `src.tests.test_context` | Check role order, Unicode, input limits and response reserve. Compare estimates with provider usage separately on a measured run. |
| MP03 · Recall | `src.tests.test_virtual` | A sixth question requires an earlier fact after restart. Check its absence from the initial context and summary. |
| MP04 · Archival storage | `src.tests.test_recall`, `src.tests.test_retriever` | Inspect a later page, its scope and citations. Reject a stale page, revoked source or other owner. |
| MP05 · Events and tools | `src.tests.test_control`, `src.tests.test_turns` | Check feedback, heartbeat, yield and final action limits. Cancel a delayed operation and inspect effects. |
| MP06 · Pressure | `src.tests.test_pressure` | Exercise two warning and summary cycles. A failed update preserves prior coverage. A correction invalidates obsolete derivatives. |
| MP07 · Delayed consistency | `src.tests.test_dialogue` | Compare full recall with recent context and summary arms after five sessions. Require support for the answer. |
| MP08 · Openers | `src.tests.test_dialogue` | Check persona relevance and unsupported or revoked personalization. The synthetic opener uses a proxy without independent human grading. |
| MP09 · Document reading | `src.tests.test_doc_study` | Vary support position and retrieval count. Compare a fixed window, truncation and iterative pages with matched evidence. |
| MP10 · Nested lookup | `src.tests.test_doc_study` | Vary depth, ordering and call limits. Check the entire path, including missing links and cycles. |

### Reading an individual result

Suppose two distinct passages A and B support a claim. The top three results are X, A and Y. One of two supporting passages was found, so recall is 1/2. One of three result slots is relevant, so precision is 1/3. The first relevant passage is second, so reciprocal rank is 1/2. Returning A twice cannot add a second hit. If the final answer cites X alone, it fails the evidence check even if the number is right. Reproduce the ranking arithmetic with `python -B -m src.tests src.tests.test_eval.Evaluation.test_intersection`.

### Choosing an execution mode

Use `--offline` for scorer regression, `--retrieval-only` for the indexed passage path with cached embeddings, or `--live` for local model generation. Each requires its own directory and original execution identity. Use an explicit synthetic smoke plan first. This planning command makes no model calls.

```powershell
python -B -m src.evaluation.evaluate --plan --suite smoke --seed 42 --limit 2 --output-dir $runs
```

Inspect the selected scenario IDs and cost estimate. When intentionally measuring a local model, use `--live --frozen-plan` with that plan file and a private output directory. Expect real model calls. Keep the model digest, generation settings, source fingerprint, actual counters, and failed observations together. Check the source and dependency identities before comparing two runs. A fresh build requires fresh evidence. Never substitute a later answer for a failed recorded turn.

The evaluator returns 0 on a successful graded run and 1 for a report that fails its criteria. Budget exhaustion reports incomplete work with exit 2. CLI argument errors can also produce 2. Inspect the message and private progress file before resuming. A failed configuration, missing cache or incompatible checkpoint needs correction before a result can be interpreted. Only the full approved synthetic replay can be exported through the aggregate publication check.
