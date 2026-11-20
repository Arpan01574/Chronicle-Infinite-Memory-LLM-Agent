# Testing Chronicle

The [GitHub Actions workflow](../../.github/workflows/offline.yml) runs on pushes and pull requests. You can also start **Offline checks** manually under **Actions**. Before dependency installation, the workflow compares tracked paths with the [release inventory](../../src/tests/release-files.txt). An extra or missing file fails the job. The tests use synthetic conversations on Windows and Linux without a live model or private benchmark data.

For application setup, use the [quick start](../../README.md#quick-start). For development checks, use Python 3.13 in a dedicated virtual environment. Install the runtime requirements together with the development group, which includes the evaluation tools. Run commands here so imports resolve to this checkout’s `src/` package.

```console
python -m pip install "pip>=25.1"
python -m pip install -r requirements.txt --group dev
python -m pip check
python -B -m src.tests
```

The default command discovers tests in a temporary copy of the listed source files. It uses synthetic owners, disposable databases, local services on loopback and controlled model responses. You can leave Ollama stopped and the embedding cache empty. A test failure or setup error returns a nonzero exit status. Add new tests to the source inventory.

Open the [saved results report](../assets/benchmarks/index.html) locally to filter the 135 matched verdicts or inspect model use across 500 requests. These charts need only a browser. The commands below cover the public test suite and synthetic evaluation fixtures.

For charts from new fixture runs, use `python -m pip install -r requirements.txt --group evaluation`. The [Ragas checks](../evaluation/README.md) use a separate environment. The runtime and offline tests never need that group.

## Choosing a smaller run

| Command | What runs | Additional requirements |
| --- | --- | --- |
| `python -B -m src.tests --group fast` | Isolation, configuration, privacy, scoring, study logic and tools | None |
| `python -B -m src.tests --group integration` | Remaining offline tests, including Django, the client boundary, real parsers, SQLite, persistent Chroma, cancellation and paired safety controls | Free loopback ports |
| `python -B -m src.tests --group cached` | Aurora document and multi-session memory checks using local embeddings | Run `python app.py prepare` separately to populate the MiniLM cache |
| `python -B -m src.tests --group browser` | Temporary Django and Chainlit session in headless Chrome, including upload, citations, deletion and reopening a deleted link | Installed Chrome, cached MiniLM and permission to start local processes |
| `python -B -m src.tests --group ollama` | Verify the local model identity and context using daemon metadata only | Running local Ollama with the configured model installed |

The first two groups partition the default run. The other groups are explicit integrations. Missing prerequisites for a selected integration should be resolved before counting it as verified. None of these commands requests a real model completion.

Pass a unittest selector to isolate a failure, for example `python -B -m src.tests src.tests.test_operations -v`. Use `python -B -m src.tests discover -v -s src/tests -t .` to see individual test names.

Python audit hooks reject unexpected external connections and attempts to read private stores in participating test processes. These checks catch mistakes in the suite. They cannot isolate arbitrary native code or replace operating-system permissions. The browser check also intercepts off-site requests. Keep personal data and live model evaluation separate from development tests.

## Reproducing continuous integration

After installing the development requirements, run these commands from a clean source tree.

```console
python -m pip check
python -B -m src.tests.check_release
python -B -m ruff check --no-cache app.py src
python -B -m src.tests
```

Dependency installation uses the package index. The remaining steps use synthetic data and local processes. The runner checks for generated files in its fresh checkout, including ignored files. Keep virtual environments outside that checkout when reproducing the cleanliness check.

The release check compiles the reviewed Python files in memory, checks dependency pins and local links, parses UI settings and assets, and rebuilds an offline report. Direct requirements are pinned. Transitive versions can still vary across installs. The [Ruff rules](../../pyproject.toml) check syntax and Pyflakes errors. Any failed command fails the job. A change to the synthetic inputs, selection order or labels requires review of the plan digests in `src/tests/test_release.py` alongside the evaluation protocol.

The [Chainlit repository](https://github.com/Chainlit/chainlit) is archived. Keep this pinned frontend on loopback. Before changing it, check the packaged build, authenticated downloads, restart, network requests and keyboard operation in the real browser group.

## Contributing

Keep scoring code in `src/evaluation/` and UI assets in `src/ui/assets/`. At startup the [UI builder](../../src/ui/frontend.py) copies the approved assets into the private Chainlit runtime. Browser URLs keep the `/public/` prefix. Add new assets to the builder and the release inventory.

Start with a failing synthetic case. Include a permitted path and a denied or interrupted path for changes to tool permissions, ingestion or memory. Update the source inventory, the relevant [operator guide](operations.md) and any changed model or storage assumptions. Include the commands you ran, platform, failures and skipped integrations in your change description.

Share reproducible synthetic inputs and aggregate counts. Keep personal prompts, workspace snapshots, credentials, generated logs and model files outside the repository. Review staged files before publishing. GitHub Actions runs after upload. Read [project and asset notes](notices.md) before proposing new bundled assets.
