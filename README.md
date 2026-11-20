<div align="center">
  <img src="src/ui/assets/favicon.svg" width="68" height="68" alt="">
  <h1>Chronicle</h1>
  <p><strong>A local AI assistant with persistent memory and document citations.</strong><br>
  Keep useful facts across chats, ask questions about your files and verify answers against their sources.</p>
</div>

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

Try `Calculate 24 / 6` → **4.0**. Open chat through the launcher each time. The browser receives a single-use link for this session. Anyone who can run Chronicle under your OS account can open your workspace.

### CLI Commands

Run these in PowerShell from the repository root after setup. Use the same environment and `CHRONICLE_HOME` as the web app.

```powershell
& $py -m src.engine --thread cli
& $py -m src.engine --thread cli --trace --ask "/calc sqrt(81)"
& $py -m src.ingest .\samples\project-aurora.pdf --thread cli
```

The first command opens chat. The second runs one request and shows the route and call counts. The third indexes a PDF in that conversation. Use `--help` for all CLI options.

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
| Retention | `/retention` | Preview memory and deletion controls. |
