"""Conversation libraries. SQLite owns the manifest and vector snapshots."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import threading
from uuid import uuid4
import numpy as np

from src.storage.store import Store
from src.storage import operations
from src.files import pdf_reader
from src.retrieval import indexing, vectors as persistent
from src.retrieval.indexing import DIM, MODEL
from src.agent import control

BATCH = 32
TOP_K = 3
CUTOFF = 0.42
GATE = threading.Lock()


def chunk_text(text):
    start = 0
    while start < len(text):
        end = min(start + 500, len(text))
        if end < len(text):
            split = max(text.rfind(c, start + 300, end) for c in (" ", "\n", "."))
            if split != -1:
                end = split + 1
        if value := text[start:end].strip():
            yield value
        if end == len(text):
            break
        start = end - 50


def extract(raw, suffix, model=None, stop=None):
    pages = (
        pdf_reader.read(raw, stop) if suffix == ".pdf" else [raw.decode("utf-8-sig")]
    )
    if sum(map(len, pages)) > pdf_reader.MAX_TEXT:
        raise OverflowError("Document too long")
    parts = []
    for page, text in enumerate(pages, 1):
        if re.search(r"[\x00-\x08\x0b\x0e-\x1f]", text):
            raise ValueError("Binary data")
        for part in chunk_text(text):
            if stop and stop.is_set():
                raise InterruptedError
            for covered in indexing.coverage(part, model):
                parts.append(dict(text=covered, page=page))
                if len(parts) > 500:
                    raise OverflowError("Document too long")
    return parts


class EncoderUnavailable(RuntimeError):
    pass


def encoder(path):
    try:
        return cached_encoder(path, indexing.validate_cache(path))
    except (OSError, RuntimeError, ImportError) as error:
        raise EncoderUnavailable(str(error)) from None


@lru_cache(maxsize=1)
def cached_encoder(path, stamps):
    from src.core.config import EMBEDDING_FILES as required

    if not all((path / n).is_file() for n in required):
        raise RuntimeError("Run python app.py prepare")
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    class Local(ONNXMiniLM_L6_V2):
        def _download_model_if_not_exists(self):
            pass

    model = Local(preferred_providers=["CPUExecutionProvider"])
    model.DOWNLOAD_PATH = path.parent
    return model


def encode(cfg, texts, stop=None, embed=None):
    batches = []
    with control.acquire(GATE):
        model = embed or encoder(cfg.embedding)
        for start in range(0, len(texts), BATCH):
            control.check()
            if stop and stop.is_set():
                raise InterruptedError()
            batch = texts[start : start + BATCH]
            v = np.asarray(model(batch), dtype="<f4")
            control.check()
            if (
                v.shape != (len(batch), DIM)
                or not np.isfinite(v).all()
                or not np.isfinite(np.linalg.norm(v, axis=1)).all()
                or np.any(np.linalg.norm(v, axis=1) < 1e-7)
            ):
                raise ValueError("Embedding contract mismatch")
            batches.append(v / np.linalg.norm(v, axis=1, keepdims=True))
    return np.concatenate(batches)


class Documents:
    def __init__(self, session, embed=None, *, reference=False):
        self.reference = reference
        self._session = session
        self.store = Store(session)
        self.embed = embed
        self.trace = {}
        self.searches = []

    @property
    def session(self):
        if self.store.session != self._session:
            raise PermissionError("Library scope changed")
        self._session.check()
        return self._session

    def vectors(self, texts, stop=None):
        return encode(self.session.cfg, texts, stop, self.embed)

    def inventory(self):
        with self.store.transaction(read_only=True) as db:
            return db.execute(
                "SELECT name,version,source_id,passages FROM documents WHERE thread=? ORDER BY name",
                (self.session.thread,),
            ).fetchall()

    def matching_sources(self, words, *, skills=False):
        """Pin matches from the active chat only. Never load embeddings for routing."""
        from src.retrieval import evidence

        named = evidence.Selection()
        active = evidence.Selection()
        topic = False
        with self.store.transaction(read_only=True) as db:
            rows = db.execute(
                """SELECT name,version,json_extract(chunks,'$[0].text') AS opening
                FROM documents WHERE thread=? ORDER BY name""",
                (self.session.thread,),
            )
            for row in rows:
                control.check()
                active.include(row["name"], row["version"])
                match = evidence.source_match(words, row["name"], row["opening"])
                if skills and evidence.phrase_match(
                    evidence.SKILL_PHRASES, row["opening"]
                ):
                    match = "named"
                if match == "named":
                    named.include(row["name"], row["version"])
                elif match == "topic":
                    topic = True
        # Topic overlap can trigger retrieval but cannot rule out a relevant
        # passage later in a different document in this conversation.
        return active if topic and not named else named

    def rows(self, only=()):
        thread = self.session.thread
        sql = "SELECT name,source_id,version,model,chunks,embeddings,signature FROM documents WHERE thread=?"
        if only:
            if len(only) > 500:
                raise ValueError("Too many selected files")
            sql += " AND name IN (" + ",".join("?" for _ in only) + ")"
        with self.store.transaction(read_only=True) as db:
            return db.execute(sql + " ORDER BY name", (thread, *only)).fetchall()

    def parts(self, raw, suffix, stop):
        path = self.session.cfg.embedding
        model = (
            None
            if self.embed
            else indexing.tokenizer(path, indexing.validate_cache(path))
        )
        return extract(raw, suffix, model, stop)

    def add(self, path, name, replace=None, stop=None, *, expected=None):
        session = self.session
        suffix = Path(name).suffix.lower()

        def report(status, count=0, **extra):
            return dict(
                name=name,
                status=status,
                chunks=count,
                reason=status,
                next_action=indexing.HELP[status],
                canonical=extra.get("source"),
                version=extra.pop("version", None),
                **extra,
            )

        if (
            suffix not in (".md", ".txt", ".pdf")
            or Path(name).name != name
            or len(name) > 150
            or re.search(r"[\x00-\x1f/\\]", name)
        ):
            return report("unsupported")
        try:
            if Path(path).is_symlink() or not Path(path).is_file():
                return report("read_failed")
            with Path(path).open("rb") as src:
                raw = src.read(self.session.cfg.max_bytes + 1)
        except OSError:
            return report("read_failed")
        if len(raw) > self.session.cfg.max_bytes:
            return report("oversize")
        if stop and stop.is_set():
            return report("cancelled")
        digest = hashlib.sha256(raw).hexdigest()
        thread = session.thread

        def existing(db):
            if (
                expected is not None
                and not db.execute(
                    "SELECT 1 FROM documents WHERE thread=? AND name=? AND version=?",
                    (thread, replace, expected),
                ).fetchone()
            ):
                return report("conflict")
            if (
                replace
                and not db.execute(
                    "SELECT 1 FROM documents WHERE thread=? AND name=?",
                    (thread, replace),
                ).fetchone()
            ):
                return report("missing")
            old = db.execute(
                "SELECT name,source_id,version,passages FROM documents WHERE thread=? AND digest=?",
                (thread, digest),
            ).fetchone()
            if old:
                status = (
                    "conflict" if replace and replace != old["name"] else "duplicate"
                )
                index = persistent.current(session)
                if (
                    status == "duplicate"
                    and index
                    and index.pending(thread, "document")
                ):
                    status = "index_pending"
                return report(
                    status,
                    old["passages"],
                    source=old["name"],
                    source_id=old["source_id"],
                    version=old["version"],
                )

        try:
            with self.store.transaction() as db:
                self.store.ensure(db)
                token = operations.revision(db, session)
                if (
                    Path(path)
                    .resolve()
                    .is_relative_to((session.cfg.ui_root / ".files").resolve())
                ):
                    from src.storage.retention import register

                    register(db, session.cfg, thread, Path(path).resolve(), raw)
                if old := existing(db):
                    return old
            parts = self.parts(raw, suffix, stop)
        except pdf_reader.Rejected as exc:
            return report(str(exc))
        except (InterruptedError, operations.Expired):
            return report("cancelled")
        except RuntimeError:
            return report("encoder_unavailable")
        except OverflowError:
            return report("oversize")
        except Exception:
            return report("invalid")
        if not parts:
            return report("blank")
        try:
            vectors = self.vectors([p["text"] for p in parts], stop)
            chunks = json.dumps(parts)
            vector_bytes = vectors.tobytes()
            signature = indexing.signature(chunks, vector_bytes)
            version = uuid4().hex
            with self.store.transaction() as db:
                if stop and stop.is_set():
                    return report("cancelled")
                operations.live(db, thread)
                if old := existing(db):
                    return old
                operations.require(db, session, token)
                if replace:
                    row = db.execute(
                        "SELECT source_id,version FROM documents WHERE thread=? AND name=?",
                        (thread, replace),
                    ).fetchone()
                    key = row[0]
                    source = replace
                    db.execute(
                        "UPDATE elements SET body=json_set(body,'$.superseded',1) WHERE thread=? AND json_extract(body,'$.version')=?",
                        (thread, row[1]),
                    )
                    db.execute(
                        "DELETE FROM documents WHERE thread=? AND name=?",
                        (thread, replace),
                    )
                    db.execute("DELETE FROM turns WHERE thread=?", (thread,))
                else:
                    source = name
                    if db.execute(
                        "SELECT 1 FROM documents WHERE thread=? AND name=?",
                        (thread, name),
                    ).fetchone():
                        candidate = Path(name)
                        source = (
                            f"{candidate.stem[:126]}-{digest[:12]}{candidate.suffix}"
                        )
                        if db.execute(
                            "SELECT 1 FROM documents WHERE thread=? AND name=?",
                            (thread, source),
                        ).fetchone():
                            return report("conflict")
                    key = uuid4().hex
                db.execute(
                    """INSERT INTO documents(thread,name,version,original,model,chunks,embeddings,suffix,signature,digest,source_id,passages)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        thread,
                        source,
                        version,
                        raw,
                        MODEL,
                        chunks,
                        vector_bytes,
                        suffix,
                        signature,
                        digest,
                        key,
                        len(parts),
                    ),
                )
                from src.storage.events import emit

                emit(
                    db,
                    thread,
                    session.episode,
                    "replace" if replace else "attach",
                    detail={"version": version, "source_id": key},
                )
                emit(
                    db,
                    thread,
                    session.episode,
                    "upload_complete",
                    detail={"version": version},
                    operation=version,
                )
                if stop and stop.is_set():
                    raise InterruptedError()
            index = persistent.current(session)
            status = (
                "index_pending"
                if index and index.pending(thread, "document")
                else "indexed"
            )
            return report(
                status, len(parts), source=source, source_id=key, version=version
            )
        except (InterruptedError, operations.Expired):
            return report("cancelled")
        except Exception:
            return report("index_failed")

    def rebuild(self, stop=None):
        session = self.session
        index = persistent.current(session)
        with self.store.transaction() as db:
            self.store.ensure(db)
            token = operations.revision(db, session)
            rows = db.execute(
                "SELECT version,digest,suffix,original FROM documents WHERE thread=? ORDER BY name",
                (session.thread,),
            ).fetchall()
        updates = []
        for row in rows:
            raw = row["original"]
            if hashlib.sha256(raw).hexdigest() != row["digest"]:
                raise ValueError("Stored original failed verification")
            parts = self.parts(raw, row["suffix"], stop)
            if not parts:
                raise ValueError("No valid text in stored original")
            chunks = json.dumps(parts)
            data = self.vectors([part["text"] for part in parts], stop).tobytes()
            updates.append(
                (
                    MODEL,
                    chunks,
                    data,
                    indexing.signature(chunks, data),
                    len(parts),
                    session.thread,
                    row["version"],
                )
            )
        with self.store.transaction() as db:
            operations.require(db, session, token)
            for change in updates:
                if stop and stop.is_set():
                    raise InterruptedError()
                cursor = db.execute(
                    "UPDATE documents SET model=?, chunks=?, embeddings=?, signature=?, passages=? WHERE thread=? AND version=?",
                    change,
                )
                if cursor.rowcount != 1:
                    raise RuntimeError("Document changed during rebuild")
        if index and not updates:
            index.sync()
        if index and index.pending(session.thread, "document"):
            raise persistent.Pending("Rebuild pending")
        return len(updates)

    def preview(self, selected):
        self.session.check()
        return [
            dict(
                **json.loads(row["chunks"])[0],
                id=row["version"] + ".0",
                source=row["name"],
                version=row["version"],
            )
            for row in self.rows(selected)
            if row["name"] in selected
        ]

    def passages(self, selected):
        hits = []
        for row in self.rows(selected):
            parts = json.loads(row["chunks"])
            indexing.unpack(row, len(parts))
            hits.extend(
                dict(
                    **part,
                    id=f"{row['version']}.{n}",
                    source=row["name"],
                    source_id=row["source_id"],
                    version=row["version"],
                    position=n,
                )
                for n, part in enumerate(parts)
            )
        self.start_search("", selected, "summary")
        self.trace["returned"] = [hit["id"] for hit in hits]
        return hits

    def start_search(self, query, only, kind):
        self.trace = dict(
            call=len(self.searches) + 1,
            query=query,
            kind=kind,
            thread=self.session.thread,
            allowed=list(only),
            raw=[],
            returned=[],
            windows=[],
            next_offset=None,
        )
        self.searches.append(self.trace)

    def visible(self, used):
        visible = [r["id"] for r in used if "id" in r]
        for search in self.searches:
            hits = search["returned"]
            search["windows"].append(
                dict(
                    packed=[i for i in hits if i in visible],
                    dropped=[i for i in hits if i not in visible],
                )
            )

    def search(self, query, k=None, cutoff=CUTOFF, only=(), offset=0, *, notes=False):
        self.session.check()
        from src.retrieval.evidence import intent
        from src.retrieval.reranking import PAGE

        if k is None:
            k = PAGE if self.session.cfg.rerank and not self.reference else TOP_K

        query = intent(query).query
        if type(offset) != int or not 0 <= offset <= 10000:
            raise ValueError("Invalid offset")
        if (
            type(k) != int
            or not 1 <= k <= 10000
            or not -1 <= cutoff <= 1
            or (notes and only)
        ):
            raise ValueError("Invalid search scope")
        self.start_search(query, only, "archive" if notes else "query")
        if not self.reference:
            from src.retrieval.retriever import retrieve

            return retrieve(self, query, k, cutoff, only, offset, notes)
        if notes or persistent.current(self.session):
            raise PermissionError(
                "Exact comparisons require an isolated evaluation workspace"
            )
        self.trace["backend"] = "exact-reference"
        rows = self.rows(only)
        if not rows:
            return []
        passages = {}
        embeddings = []
        for row in rows:
            parts = json.loads(row["chunks"])
            embeddings.extend(indexing.unpack(row, len(parts)))
            for i, part in enumerate(parts):
                key = f"{row['version']}.{i}"
                passages[key] = dict(
                    **part,
                    id=key,
                    source=row["name"],
                    source_id=row["source_id"],
                    version=row["version"],
                    position=i,
                )
        q = self.vectors([query])[0]
        keys = list(passages)
        ranked = rank(keys, np.asarray(embeddings), q, k + offset)[offset:]
        if len(keys) > k + offset:
            self.trace["next_offset"] = k + offset
        hits = []
        for key, score in ranked:
            self.trace["raw"].append((key, score))
            if score >= cutoff:
                hits.append(dict(**passages[key], score=score))
                self.trace["returned"].append(key)
        current = {r["name"]: r["version"] for r in self.inventory()}
        if any(current.get(r["name"]) != r["version"] for r in rows):
            self.searches.clear()
            self.trace = {"raw": [], "returned": []}
            raise operations.Expired()
        return hits


def rank(keys, embeddings, q, k, *, metrics=None):
    """Exact comparison for explicit reference runs with normalized embeddings."""
    from time import perf_counter

    if k < 1:
        raise ValueError("Expected a positive result count")
    start = perf_counter()
    matrix = np.asarray(embeddings, dtype="<f4")
    built = perf_counter()
    scores = np.einsum("ij,j->i", matrix, q)
    order = np.argsort(-scores, kind="stable")[:k]
    if metrics is not None:
        metrics.update(build=built - start, query=perf_counter() - built)
    return [(keys[i], float(scores[i])) for i in order]
