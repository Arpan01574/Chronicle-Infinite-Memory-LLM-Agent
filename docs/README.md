# Chronicle documentation

[Project home](../README.md) · [Local player](assets/demo/index.html) · [Walkthrough](guides/walkthrough.md) · [Aurora files](../samples/README.md)

| Start here | Read next |
| --- | --- |
| **Run the assistant** | [Setup](guides/operations.md#start-a-private-workspace) · [Chat controls](guides/operations.md#chat-controls) · [CLI](guides/operations.md#command-line) · [Troubleshooting](guides/operations.md#if-a-step-fails) |
| **Follow the demo** | [Sample workflow](guides/walkthrough.md#follow-along) · [Source check](guides/walkthrough.md#check-the-answer) · [Club notice](../samples/stargazing-night.txt) |
| **Inspect the system** | [MemGPT and Chronicle](research/memgpt.md) · [Architecture](assets/architecture/chronicle-architecture.svg) · [Django API](guides/backend.md) · [Search and generation](guides/operations.md#which-path-runs) |
| **Manage data** | [Memory](guides/memory.md) · [Document versions](guides/documents.md) · [Backup and recovery](guides/recovery.md) |
| **Read the results** | [500 queries](evaluation/README.md#500-prompt-study) · [135 matched responses](evaluation/README.md#raw-hermes-vs-saved-chronicle) · [Grading method](evaluation/protocol.md#review-saved-answers) · [Reranking](guides/documents.md#local-reranking) · [Interactive charts](assets/benchmarks/index.html) |
| **Tests and benchmarks** | [GitHub Actions](../.github/workflows/offline.yml) · [Test groups](guides/testing.md#choosing-a-smaller-run) · [Public examples](evaluation/README.md#reproduce-a-run) · [Index and reranking](guides/documents.md#diagnostic-benchmark) |
| **Review permissions** | [Security](guides/security.md) · [Paired safety checks](guides/safety.md) · [Asset notices](guides/notices.md) |

## Demo

Play the [narrated video](assets/demo/Chronicle-demo.mp4) with `python app.py videos` or open [the local player](assets/demo/index.html) in your browser. Playback works offline without a running model or an account.

Use the [practice prompts](guides/walkthrough.md) to repeat the exercise. Compare the cited answer to the original notice, download a PDF and check what happens when the notice omits a price.

## Assets

| Directory | Contents |
| --- | --- |
| `assets/demo/` | [Full-window player](assets/demo/index.html) and narrated MP4 |
| `assets/screenshots/` | [Current chat, code and document views](../README.md#product-tour) |
| `assets/architecture/` | [Editable system diagram](assets/architecture/chronicle-architecture.svg) |
| `assets/benchmarks/` | [Benchmark report](assets/benchmarks/index.html) and seven charts, including [paired outcomes](assets/benchmarks/paired.png) and [model usage](assets/benchmarks/generation.png) |
| `assets/badges/` | Local technology labels for the project page |
