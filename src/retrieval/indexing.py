"""Immutable MiniLM input policy and embedding contract."""

from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import numpy as np

HASHES = {
    "config.json": "b567c7d5a55b636c95186aaf993f9a8920842b7e05a9e703e68b23cab2c3a670",
    "model.onnx": "4f148ba8ae9c2c7fbee4af2b132db8d06c6a6545b47fc83bbb98c3d22b8393e6",
    "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    "tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    "tokenizer_config.json": "7702051bbc4953b94d47fa1d61b42ed4cbb3c71b501a8dd7183a823f8bea1f20",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
DIM = 384
LIMIT = 256
HELP = {
    "indexed": "Ready for retrieval.",
    "duplicate": "Use the existing source.",
    "missing": "Check the replacement name.",
    "unsupported": "Choose a PDF, TXT or Markdown file.",
    "read_failed": "Check path and file permissions.",
    "cancelled": "Retry if still needed.",
    "oversize": "Split the file into smaller inputs.",
    "blank": "Provide a text-bearing file.",
    "encrypted": "Use a readable unencrypted copy.",
    "scanned": "Apply OCR locally before upload.",
    "invalid": "Check document structure and UTF-8 encoding.",
    "timeout": "Simplify the PDF or split its pages.",
    "parser_failed": "Check parser resources.",
    "limit_unavailable": "Enable process memory limits before processing PDFs.",
    "encoder_unavailable": "Verify the prepared local embedding cache.",
    "index_failed": "Check storage and embeddings before retrying.",
    "index_pending": "Source saved. Indexing pending. Verify embeddings and rebuild before searching.",
    "conflict": "Check the named target and current version.",
}


def install(db, session):
    db.execute("ALTER TABLE documents ADD COLUMN suffix TEXT")
    db.execute("ALTER TABLE documents ADD COLUMN signature TEXT")
    for thread, name, header in db.execute(
        "SELECT thread,name,substr(original,1,5) FROM documents"
    ):
        kind = ".pdf" if header == b"%PDF-" else ".txt"
        db.execute(
            "UPDATE documents SET suffix=? WHERE thread=? AND name=?",
            (kind, thread, name),
        )


def signature(chunks, vectors):
    from hashlib import sha256

    digest = sha256(chunks.encode())
    digest.update(vectors)
    return digest.hexdigest()


def versions(db, session):
    from uuid import uuid4

    db.execute("DROP TRIGGER track_source")
    for table in ("documents", "sources"):
        db.execute(f"ALTER TABLE {table} ADD COLUMN digest TEXT")
        db.execute(f"ALTER TABLE {table} ADD COLUMN source_id TEXT")
        db.execute(f"UPDATE {table} SET digest=version")
    for thread, name in db.execute(
        "SELECT DISTINCT thread,name FROM sources"
    ).fetchall():
        key = uuid4().hex
        for table in ("documents", "sources"):
            db.execute(
                f"UPDATE {table} SET source_id=? WHERE thread=? AND name=?",
                (key, thread, name),
            )
    db.execute("CREATE UNIQUE INDEX unique_bytes ON documents(thread,digest)")
    db.execute("CREATE UNIQUE INDEX unique_source ON documents(thread,source_id)")
    db.execute("ALTER TABLE documents ADD COLUMN passages INTEGER")
    db.execute("UPDATE documents SET passages=json_array_length(chunks)")
    db.execute("""CREATE TRIGGER track_source AFTER INSERT ON documents BEGIN
        INSERT INTO sources(thread,name,version,digest,source_id) VALUES(new.thread,new.name,new.version,new.digest,new.source_id);
        DELETE FROM retired_sources WHERE thread=new.thread AND version=new.digest;
        END""")


CONTRACT = dict(
    parser="pypdf-6.20.1-strict:1",
    normalization="utf8-sig:strip:1",
    splitter="500:50:wp256:2",
    tokenizer=HASHES["tokenizer.json"],
    weights=HASHES["model.onnx"],
    encoder="onnx-minilm-L6-v2",
    dim=DIM,
    dtype="<f4",
    distance="cosine",
    vectors="unit-l2:1",
)
MODEL = json.dumps(CONTRACT, sort_keys=True, separators=(",", ":"))


def validate_cache(path):
    try:
        stamps = tuple(
            (
                (path / name).stat().st_size,
                (path / name).stat().st_mtime_ns,
                (path / name).stat().st_ctime_ns,
            )
            for name in HASHES
        )
    except OSError:
        raise RuntimeError("Run python app.py prepare") from None
    return verify(path, stamps)


@lru_cache(maxsize=2)
def verify(path, stamps):
    for name, expected in HASHES.items():
        with (path / name).open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != expected:
                raise RuntimeError(
                    "Local encoder files changed. Verify the MiniLM cache."
                )
    return stamps


@lru_cache(maxsize=2)
def tokenizer(path, stamps):
    from tokenizers import Tokenizer

    model = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
    model.no_truncation()
    model.no_padding()
    return model


def coverage(text, model):
    if model is None:
        yield text
        return
    while text:
        encoded = model.encode(text)
        if len(encoded.ids) <= LIMIT:
            yield text
            return
        # Reserve both model special tokens. Re-encode to catch boundary changes.
        end = encoded.offsets[LIMIT - 2][1]
        while end and len(model.encode(text[:end]).ids) > LIMIT:
            end -= 1
        if end <= 0:
            raise ValueError("Invalid tokenizer offset")
        yield text[:end]
        text = text[end:].lstrip()


def unpack(row, count):
    if row["signature"] != signature(row["chunks"], row["embeddings"]):
        raise RuntimeError("Document cache is inconsistent. Rebuild the document index")
    if row["model"] != MODEL or count < 1 or len(row["embeddings"]) != 4 * DIM * count:
        raise RuntimeError("Rebuild the document index")
    matrix = np.frombuffer(row["embeddings"], dtype="<f4").reshape(-1, DIM)
    if not np.isfinite(matrix).all() or not np.allclose(
        np.linalg.norm(matrix, axis=1), 1, atol=1e-4
    ):
        raise RuntimeError("Invalid cached vectors. Rebuild the document index")
    return matrix
