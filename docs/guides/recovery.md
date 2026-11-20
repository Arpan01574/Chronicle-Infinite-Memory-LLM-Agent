# Workspace backup and recovery

[Setup](operations.md) · [Storage](memory.md) · [Recovery commands](../../src/storage/recovery.py)

Chronicle saves the profile, conversations, event history, summaries, documents and managed attachments in `chronicle.sqlite3`. A snapshot pairs that database with `owner.json`, which contains the owner identity and signing secret. A workspace initialized with a password also includes its verifier. Keep the workspace and backups private. Store a trusted copy of the manifest separately. Its checksums detect changes to the files, but the manifest is unsigned.

## Create and verify a backup

Stop the app and any other writers. Run these commands from the project root. If you use a custom workspace, set `CHRONICLE_HOME` to its absolute path. Choose a new backup directory outside the workspace and the repository. Its parent must exist.

```powershell
$py = Join-Path $PWD '.venv-local\Scripts\python.exe'
$workspace = & $py -c "from src.core.config import Settings; print(Settings().root)"
if ($LASTEXITCODE -or !$workspace) { throw "Cannot locate the Chronicle workspace" }
$user = (Get-Content -Raw -LiteralPath (Join-Path $workspace "owner.json") | ConvertFrom-Json).owner
$snapshot = Read-Host "New private backup path"
& $py -m src.storage.recovery backup $workspace --owner $user --destination $snapshot
if ($LASTEXITCODE) { throw "Backup failed" }
& $py -m src.storage.recovery verify $snapshot --owner $user
if ($LASTEXITCODE) { throw "Verification failed" }
```

The SQLite backup API includes committed writes in the write-ahead log. Verification checks file hashes, owner identity, database integrity, foreign keys and schema version. Keep separate copies of CLI downloads, custom interface settings and other files you need outside the database.

## Restore into a new directory

Use the same PowerShell session. Supply a new location under an existing parent, separate from the original workspace and backup.

```powershell
$recovered = Read-Host "New private recovery path"
& $py -m src.storage.recovery restore $snapshot --owner $user --destination $recovered
if ($LASTEXITCODE) { throw "Restore failed" }
$env:CHRONICLE_HOME = $recovered
& $py app.py doctor
```

Restore verifies the snapshot, checks the staged copy and publishes it by renaming the directory. Keep the original workspace until you have checked the restored profile, thread counts and attachments. Start the recovered workspace with `& $py app.py` and try a known document question. ChromaDB rebuilds its index from stored passages. Inspect `/status` and retry pending work with `/cleanup`. See [document indexing](documents.md) for diagnosis.
