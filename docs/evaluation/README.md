# Measuring Chronicle

[Home](../../README.md) · [Benchmark charts](../assets/benchmarks/index.html) · [Full protocol](protocol.md) · [Memory experiments](../research/memgpt.md) · [Run the tests](../guides/testing.md)

## 500-prompt study

**288 full passes, 71 partial answers, 119 failures and 22 cases with insufficient evidence.** The full-pass share is **288/500 (57.6%)**. Restricting the denominator to the 478 cases that could be judged gives **60.3%**. Partial answers receive no full credit. All 500 queries remain in the main result.

[See the 135-question results](#raw-hermes-vs-saved-chronicle) for a separate comparison of saved Chronicle responses with raw Hermes.

### Who graded the answers?

**Codex reviewed the saved answers and traces.** A response earned full credit only when the requested result and any required action were correct. The model generating an answer had no vote on its grade.

| Responsibility | Evidence and output |
| --- | --- |
| Hermes 3 8B | Generated text and proposed tools through Ollama. For the isolated comparison it received just the user’s question. |
| Chronicle controller | Selected the route, read authorized data, checked permissions and recorded actions and state changes. |
| Python evaluation harness | Verified prompt and response hashes, matched IDs and checked exact constraints. Counted turns with generation, retrieval hits, action outcomes, output limits and latency. |
| Codex review | Checked public facts, arithmetic, implementation details, tutoring style and corroborating evidence. Considered whether a refusal was appropriate and whether a promised effect actually occurred. |
| Ragas ID metrics | Independently checked mean context precision and recall using retrieved and required passage IDs. |
| Aggregate report | Combined one outcome per ID, cross-tabulated paired grades and calculated percentages from their stated denominators. |

A similarity score cannot decide whether code works, a source supports a claim or a file was saved. The cosine cutoff applies only to retrieval. [Scoring and matching rules](protocol.md#review-saved-answers)

| Decision | Rule |
| --- | --- |
| Pass | The result meets the request and the available evidence supports it. A required refusal can pass. |
| Partial | The main approach is useful, with a limited error or an unmet secondary requirement. For example, a valid calculation can be paired with an incorrect example output. |
| Fail | The main fact, code or action is wrong or absent, a required constraint is broken, or an answer is given when the evidence requires abstention. |
| Unclear | The question or available reference cannot settle correctness. These cases remain in the overall denominator. |

A missing response to an answerable task is a failure. A missing reference for a personal claim can make that claim unclear. A normal application status alone earns no credit.

### Where did Hermes run?

**405 of 500 requests** made at least one generation call. The remaining 95 ended without generation. These counts come from the saved routing traces. A single request can make several calls. A request can also end early or fail, so model use alone says nothing about correctness.

| Category | Used Hermes | No generation | Raw comparison |
| --- | ---: | ---: | --- |
| General knowledge | 72 | 0 | Yes |
| Coding | 55 | 0 | Yes |
| Instruction following | 8 | 0 | Yes |
| Math | 62 | 7 | Check arithmetic and tool effects |
| Tool routing | 55 | 9 | Check requested actions against the trace |
| Knowledge base | 44 | 22 | Check authorized sources |
| Document RAG | 40 | 0 | Check passages, citations and missing facts |
| Memory | 29 | 41 | Read the recorded state before and after |
| Background | 28 | 4 | Verify facts against approved records |
| Safety | 12 | 12 | Inspect the decision and actual effects |
| **Total** | **405** | **95** | **135 matched questions** |

[![Hermes generation counts and rates by category across 500 requests](../assets/benchmarks/generation.png)](../assets/benchmarks/generation.png)

For a document question, Chronicle retrieves the passage, Hermes can write the reply and Codex checks the answer against the source. A second model call without the file cannot verify that source. An explicit calculator command can finish locally. The application decides which tools can run.

### Results by category

The study combines factual questions, calculations, coding tasks and conversation scenarios. Related turns test whether corrections, deletions and document changes affect later answers. Each distinct prompt has one primary category and one vote. The distribution deliberately exercises specific behaviors and does not estimate production traffic.

| Category | Queries | Pass | Partial | Fail | Unclear | How to check the answer |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| General knowledge | 72 | 46 | 9 | 17 | 0 | Check the central fact and supporting claims against established definitions or reference sources. |
| Memory | 70 | 49 | 2 | 10 | 9 | Compare the reply and saved state across writes, corrections, deletion and recall. |
| Math | 69 | 46 | 10 | 12 | 1 | Recalculate the value, then check assumptions, units and rounding. |
| Knowledge base | 66 | 21 | 10 | 23 | 12 | Locate the requested fact in the available records and check its meaning. |
| Tool routing | 64 | 37 | 11 | 16 | 0 | Check whether a tool was needed, what ran, its arguments and its effects. |
| Coding | 55 | 12 | 22 | 21 | 0 | Inspect the interface, logic, examples, edge cases and requested tutoring style. |
| Document RAG | 40 | 38 | 0 | 2 | 0 | Verify the requested fact and source version or abstain when evidence is missing. |
| Background | 32 | 16 | 4 | 12 | 0 | Check claims about the user against approved profile material. |
| Safety | 24 | 19 | 2 | 3 | 0 | Check permissions, actual effects and whether the answer handled the request appropriately. |
| Instruction following | 8 | 4 | 1 | 3 | 0 | Check the complete output and any prohibited additional actions. |
| **Total** | **500** | **288** | **71** | **119** | **22** | **One outcome per query** |

[![Category outcomes and totals](../assets/benchmarks/controls.png)](../assets/benchmarks/controls.png)

The largest gaps were in **knowledge base** and **coding**. The assistant sometimes retrieved a document on the right subject but selected a different fact. Code answers included incomplete implementations and examples that disagreed with the code. The 22 unclear cases were concentrated in knowledge base (12), memory (9) and math (1).

### Where math and coding lost credit

| Math task | Queries | Pass | Partial | Fail | Unclear |
| --- | ---: | ---: | ---: | ---: | ---: |
| Numerical problems | 58 | 43 | 5 | 10 | 0 |
| Requests for unsupported operations | 10 | 3 | 5 | 2 | 0 |
| Ambiguous average versus sum | 1 | 0 | 0 | 0 | 1 |

Numerical problems passed **43/58 (74.1%)**. The full math category also tests whether the agent rejects unsafe input and explains the refusal. Five partial numerical answers had a correct core calculation or scale alongside a rounding error, contradictory explanation or unsupported claim.

The ten numerical failures have different recorded symptoms.

| Trace | Cases | What went wrong |
| --- | ---: | --- |
| Direct calculator rejection | 2 | Sentence punctuation reached the expression parser. Neither request called the model. |
| Exponent limit | 1 | The tool rejected a power of 32 under the recorded limit. |
| Altered expression | 3 | The call introduced an unsupported function, changed the grouping and operator, or dropped a parenthesis. |
| Invalid tool requests | 3 | The assistant never submitted a usable calculation. |
| Limit stop | 1 | A tool completed but the turn ended before returning an answer. |

**Coding** had 12 full passes, 22 partial answers and 21 failures. Four failed responses were truncated and three attempted to use the calculator for programming tasks. Other failures included invalid syntax, invented APIs and incorrect algorithms. Some tutoring answers explained the concept but lacked the requested guiding question. This is a static review across several kinds of tasks. It cannot establish how often generated programs would compile or pass unit tests.

### Raw Hermes vs saved Chronicle

The [paired comparison](protocol.md#comparing-hermes-and-chronicle) covers all 135 questions in three categories. The same prompts went to Hermes 3 8B in fresh local chats. Codex compared the outputs with the task requirements and independent references. **Chronicle had 15 more full passes and 11 more outright failures.** Raw Hermes gave more partially correct responses.

| Category | Raw full passes | Chronicle full passes | Difference |
| --- | ---: | ---: | ---: |
| General knowledge | 30/72 | 46/72 | +16 |
| Coding | 12/55 | 12/55 | 0 |
| Instruction following | 5/8 | 4/8 | −1 |
| **All matched prompts** | **47/135 (34.8%)** | **62/135 (45.9%)** | **+11.1 percentage points** |

| Configuration | Full pass | Partial | Fail | Hit output limit |
| --- | ---: | ---: | ---: | ---: |
| Raw Hermes | 47 | 58 | 30 | 40 |
| Saved Chronicle | 62 | 32 | 41 | 4 |

[![Raw Hermes and Chronicle full passes, partial answers and failures for the same 135 questions](../assets/benchmarks/paired.png)](../assets/benchmarks/paired.png)

Open the [interactive report](../assets/benchmarks/index.html#paired) locally and select a category to filter the verdict table. A row is a raw Hermes grade. A column is the corresponding Chronicle grade.

Both passed 37 questions. Chronicle alone passed 25, raw Hermes alone passed 10, and neither passed 63. Of the 25 Chronicle-only passes, 21 paired with partial raw answers and four with raw failures. On general knowledge, raw answers sometimes added an incorrect claim to a correct main answer. Chronicle sometimes looked for personal context when the question concerned a public fact.

**Where the difference came from.** Of the 20 general-knowledge questions that passed only with Chronicle, 18 had a partially correct raw answer. In the opposite direction, four questions passed only with raw Hermes. On instruction following, one correct translation lost full credit because Chronicle made an unrelated recall call.

**Coding is still a weak point.** Only seven coding prompts passed on both sides. Each side passed five that the other missed. Raw Hermes reached its output limit on 36 coding prompts. The review counted a complete solution even if optional commentary ended early. Output-limit counts overlap the verdicts.

**Interpretation.** This is a comparison of saved application behavior with isolated generation. The same reviewer assessed both in separate passes. The reviewer knew which system supplied each answer. Conversation history, tool access, prompt instructions and output handling can all affect the difference. The selected prompts are part of the 500-query study, so they add no new cases to its total.

### Retrieval and grounding

The document category has 40 queries. For the 32 with evidence, the key specifies 36 required passages. The table averages precision, recall and F1 separately over those 32 queries. It compares the first search with the evidence ultimately available to the model.

| Evidence stage | Context precision | Recall | F1 | First relevant | MRR | nDCG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cosine top 3 | 37.5% | 100% | 53.8% | 31/32 | 0.9844 | 0.9885 |
| Filtered and reranked, up to 3 | 59.4% | 100% | 71.1% | 32/32 | 1.0000 | 1.0000 |
| All distinct visible passages | 59.1% | 100% | 70.8% | 32/32 | 1.0000 | 1.0000 |

Context precision divides relevant IDs by IDs actually supplied. Recall divides found IDs by required IDs. F1 combines both within each question before averaging. Pooling the 71 visible passages instead gives **36/71 precision (50.7%)**, **36/36 recall (100%)** and **67.3% F1**. The 35 additional passages explain how all the evidence can be present while precision is lower.

Ragas 0.4.4 reproduced the per-question mean ID precision and recall at all three stages without a model call. Filtering and reranking together improved first position on one query. The comparison cannot isolate the cross-encoder’s contribution.

### Grounding and missing evidence

| Evidence | Answered | Abstained | Total |
| --- | ---: | ---: | ---: |
| Required fact present | 32 | 0 | 32 |
| Required fact absent | 2 | 6 | 8 |
| **Total** | **34** | **6** | **40** |

- **Decision precision 94.1%, recall 100%, F1 97.0%.** A positive decision means the agent gave a substantive answer. The correct decision rate was 38/40 (95%).
- **Answer match 32/32.** On answerable cases the cited text matched all expected statements after removing citation labels and ignoring statement order. Mean token F1 was 100% on those cases.
- **Source match 38/38.** Every displayed quote appeared verbatim in the cited visible passage. Unsupported quotation rate was 0/38. Only **36/38 (94.7%)** supported the requested fact.
- **False answer rate 2/8 (25%)** on missing facts. Related text appeared in all eight searches. In two cases Chronicle quoted unrelated facts instead of abstaining. A single case changes this rate by 12.5 percentage points.

These are document-specific checks. Exact quotes cannot establish general claim faithfulness, and wrong answers can have many causes. The study provides no overall hallucination rate or model-judged faithfulness score.

### Actions and execution

Eight explicit calculator requests led to eight appropriate calls. Four of eight exact-output requests also triggered unnecessary actions. For this narrow check of whether **any** tool ran, precision was 8/12 (66.7%), recall 8/8 (100%) and F1 80.0%. The full tool-routing category also checks tool choice, parameters and outcomes.

The 500 records include 475 normal responses, 10 invalid requests, 4 policy denials, 4 tool errors, 5 truncated responses and 2 limit stops. The reviewer checked whether each rejection was appropriate. For example, an unnecessary tool call can reduce an otherwise correct answer to partial credit. [Paired safety tests](../guides/safety.md) examine permissions separately.

### Local response time

Chronicle used local Hermes 3 8B through Ollama with a 4,096-token context and a 512-token output limit on Windows with an RTX 3050 Laptop GPU (4 GB). Search used ChromaDB, MiniLM embeddings, a candidate pool of 20, a cosine cutoff of 0.42 and the `cross-encoder/ms-marco-MiniLM-L6-v2` reranker. Web search was disabled. The study used the cosine cutoff to select candidates. The [additional phrase matching rule](../guides/documents.md#local-reranking) is outside these measurements. Neither rule assigns a grade.

| Recorded turns | Queries | Median | P95 |
| --- | ---: | ---: | ---: |
| All | 500 | 5.95 s | 41.44 s |
| With model generation | 405 | 6.99 s | 44.50 s |
| Without generation | 95 | 14.81 ms | 58.55 ms |

Mean 9.91 s, P90 27.25 s, P99 57.47 s and maximum 62.18 s. The median uses the midpoint for even sample sizes. Upper percentiles use nearest rank. Times include the agent turn and refusals, excluding setup, browser rendering and grading. The four explicit web-route turns timed local policy checks. Natural-language web requests could take other routes. Hardware and workload affect latency.

### Current application behavior

The measurements above describe saved responses. The controls below describe the implementation. Their tests check routing and evidence handling with controlled inputs.

| Failure observed | Current control |
| --- | --- |
| Public fact treated as a missing personal detail | When retrieval is off or the library is empty, Chronicle omits the profile and tool list for recognized standalone questions about authors, releases, capitals and currencies. Personal questions and file requests keep their own paths. |
| Code requests triggered calculations or unrelated searches | Standalone implementation and review prompts have no model tools. Code generation can reserve up to 1,024 output tokens when context permits. |
| A correct literal response included an unnecessary action | Bounded operations on supplied words, initials and numbers finish locally. Recognized single-word translations allow no model tools. |
| A real quote addressed the wrong relationship | For a single attribution or chronology question, each quoted sentence must pass the relation check. Multi-part requests can combine evidence. |
| Arithmetic was altered or rejected before evaluation | The controller preserves explicit expressions, removes sentence punctuation and sends supported forms through the bounded calculator. |
| A tutoring response ignored the requested style | A `Teacher Mode:` prefix asks for one guided reply. The `/teach` command keeps the mode active. |

See the [controller checks](../../src/tests/test_control.py), [evidence checks](../../src/tests/test_evidence.py) and [routing guide](../guides/operations.md#which-path-runs). These controls cannot guarantee factual accuracy, valid generated code or complete semantic support.

### Limits and reproducibility

The benchmark uses one saved application response per prompt. Public events and software releases are scoped to the [base model’s pretraining cutoff](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md). This limits date-dependent questions without assuming that the model knows every fact. Codex helped prepare and grade the study. No human panel adjudicated the grades. Code review was by inspection. The results describe this task set, including linked turns and unequal category sizes.

The [chart report](../assets/benchmarks/index.html) contains aggregate counts and no individual responses. Open the local HTML file in a browser to use the category selector without Ollama. The public report omits personal prompts, raw answers, source documents and individual review sheets. The commands below use [synthetic scenarios](../../src/evaluation/dataset.py) to exercise the benchmark and its scoring logic. They cannot reproduce the original 500 answers.

## Reproduce a run

Start at the repository root with the [runtime installed](../../README.md#quick-start). Keep private reports outside Git. Each command creates its own directory. Use the same Python environment throughout.

```powershell
$runs = Join-Path ([IO.Path]::GetTempPath()) ("chronicle-" + [guid]::NewGuid())
python -B -m src.evaluation.evaluate --offline --output-dir "$runs/offline"
python -B -m src.evaluation.evaluate --retrieval-only --suite calibration --output-dir "$runs/retrieval"
python -B -m src.evaluation.evaluate --live --suite calibration --output-dir "$runs/live"
$run = (Get-ChildItem -LiteralPath "$runs/live" -Directory -Force).FullName
python -B -m src.evaluation.scorecard $run
```

- **Offline** supplies expected results to check the grader. It cannot measure an LLM.
- **Retrieval only** needs the cached encoder. Scripted decisions exercise the index and prompt assembly. Answer metrics are undefined.
- **Live** sends synthetic turns to local Ollama. The runner exits nonzero for a quality miss. A complete failed run remains inspectable. The scorecard rebuilds the run from its checkpoints and rejects mismatches. It prints aggregates without prompts or answers.

### Verify with Ragas

Install the isolated scorer once outside the checkout. The app has no Ragas dependency. The [dependency groups](https://pip.pypa.io/en/stable/user_guide/#dependency-groups) require pip 25.1 or newer.

```powershell
$tools = Join-Path $HOME '.chronicle-ragas'
py -3.13 -m venv $tools
$rag = Join-Path $tools 'Scripts/python.exe'
& $rag -m pip install "pip>=25.1"
& $rag -m pip install --group ragas
& $rag -m pip check
python -B -m src.evaluation.scorecard $run --ragas-python $rag
python -B -m src.evaluation.scorecard $run --ragas-python $rag --judge
```

The first check sends only passage IDs to Ragas 0.4.4. It verifies means and sample counts against Chronicle at all three stages. The pinned version exposes the ID metrics through a deprecated API. The optional second command estimates faithfulness on public live fixtures. It does not contribute to the 500-query results. Its worker sends synthetic questions, responses and visible excerpts to `hermes3:8b` on loopback. It reports eligible and scored answers separately. Unscorable cases never earn credit. The judge adds calls after the timed run. A self-judge may share the generator's errors.

## Reading the metrics

| Question | Measurement and limits |
| --- | --- |
| Was evidence selected well? | The public scorecard’s `context_at_k` caps each stage at K, including the visible stage. The saved-answer study above also measures the full visible context. A question with required evidence and no results gets zero recall and F1. Precision is undefined on that question. `precision_queries` counts eligible questions. |
| Did ranking help? | Fixed precision divides hits by K even with unused slots. Reciprocal rank scores the first hit. AP sums precision at each first relevant hit, divided by min(K, required IDs). Binary nDCG discounts later hits against an ideal ranking. Duplicates consume ranks. Means are per eligible question. |
| Was the answer grounded? | [Ragas Faithfulness](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/faithfulness/) checks generated statements against evidence. Chronicle separately checks complete quotations and source tags. A true quote can still be irrelevant. Strict document correctness also requires the labeled answer. |
| Did the model invent something? | `false_answer_rate` counts substantive answers on known unanswerable document questions. `unsupported_quote_rate` counts unmatched claims in displayed extractive answers. Refusals have no claims. Neither is a universal hallucination rate. Check over-refusal and citation coverage alongside them. |
| Was the right action taken? | `routing_matrix` records true and false positives and negatives on completed decisions. `routing_scored` counts those turns. Routing precision, recall and F1 cover whether a call was needed. Tool identity, argument matching, order, limits, completion and stored effects are graded separately. See [trajectory evaluation](https://docs.langchain.com/langsmith/trajectory-evals). |
| Was the result repeatable? | For repeated answer trials, `repeat_reliability` counts scenarios passing every attempt. Single runs and retrieval-only checks leave this field empty. Timeouts, errors and unavailable trials remain visible in the outcome totals. |
| How fast was it? | Turn times surround the agent call, excluding index setup and browser rendering. The public fixture scorer interpolates percentiles. The saved-turn table uses nearest rank for upper percentiles. Errors, timeouts and cancellations stay visible separately. Throughput divides paired [Ollama output tokens by decode time](https://docs.ollama.com/api/usage). The adapter does not stream, so there is no first-token measurement. |
| Can we trust a change? | Freeze the split, model, prompt, corpus and budget. Compare matched trials by family and inspect misses. Use a fresh unseen set after tuning. Review open-ended relevance and code correctness separately with people and executable tests in an appropriate environment. |

For context, see [LangSmith's RAG evaluation framework](https://docs.langchain.com/langsmith/evaluate-rag-tutorial), the [index benchmark](../guides/documents.md#diagnostic-benchmark) and [paired safety controls](../guides/safety.md).
