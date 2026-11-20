"""Replayable SQLite changes and one derived, text-free Chroma index per backend."""

from contextlib import contextmanager
from hashlib import sha256
import json
import threading
from uuid import uuid4
import numpy as np

from src.agent import control
from src.retrieval import indexing
from src.storage import operations


class Pending(RuntimeError):
    """Current vectors are unavailable. Never rank a stale generation."""


def install(db, session):
    db.execute("""CREATE TABLE vector_state(
        slot INTEGER PRIMARY KEY CHECK(slot=1), workspace TEXT NOT NULL,
        active TEXT NOT NULL CHECK(active IN ('a','b')), revision INTEGER NOT NULL)""")
    db.execute("INSERT INTO vector_state VALUES(1,?,'a',0)", (uuid4().hex,))
    # Jobs deliberately outlive their source and any thread cascade.
    db.execute("""CREATE TABLE vector_jobs(
        thread TEXT NOT NULL, kind TEXT NOT NULL, version TEXT NOT NULL,
        action TEXT NOT NULL, ticket TEXT NOT NULL,
        PRIMARY KEY(thread,kind,version))""")
    for table, kind in (("documents", "document"), ("archive_notes", "note")):
        db.execute(
            f"""INSERT INTO vector_jobs
            SELECT thread,?,version,'put',hex(randomblob(16)) FROM {table}""",
            (kind,),
        )
        for op, ref, action in (
            ("INSERT", "new", "put"),
            ("DELETE", "old", "drop"),
            ("UPDATE", "new", "rebuild"),
        ):
            db.execute(f"""CREATE TRIGGER index_{table}_{op} AFTER {op} ON {table} BEGIN
                INSERT INTO vector_jobs VALUES({ref}.thread,'{kind}',{ref}.version,'{action}',hex(randomblob(16)))
                ON CONFLICT(thread,kind,version) DO UPDATE SET action=excluded.action,ticket=excluded.ticket;
                UPDATE vector_state SET revision=revision+1;
            END""")


_ACTIVE = {}
_REGISTRY = threading.Lock()


def current(session):
    with _REGISTRY:
        index = _ACTIVE.get(session.cfg.root)
        if index and index.store.session.owner != session.owner:
            raise PermissionError("Wrong index owner")
        return index


@contextmanager
def owned(store):
    """The launcher already holds the OS workspace lock."""
    root = store.session.cfg.root
    with _REGISTRY:
        if root in _ACTIVE:
            raise RuntimeError("Workspace index already open")
        index = Index(store)
        _ACTIVE[root] = index
    try:
        index.sync()
        yield index
    finally:
        with index.lock:
            index.closed = True
            client, index.client = index.client, None
            index.collection = None
            try:
                if client is not None:
                    client.close()
            finally:
                with _REGISTRY:
                    _ACTIVE.pop(root)


def opaque(*values):
    return sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def vector_id(scope, kind, version, position):
    return opaque(scope, kind, version, position)


def batches(values, size=100):
    for i in range(0, len(values), size):
        yield values[i : i + size]


class Index:
    def __init__(self, store):
        self.store = store
        self.lock = threading.RLock()
        self.closed = False
        self.client = None
        self.collection = None
        self.failed = False
        with store.transaction(read_only=True) as db:
            self.key = db.execute("SELECT workspace FROM vector_state").fetchone()[0]

    def scope(self, thread):
        return opaque(self.key, self.store.session.owner, thread)

    def pending(self, thread, kind=None):
        with self.store.transaction(read_only=True) as db:
            return self.failed or bool(
                db.execute(
                    "SELECT 1 FROM vector_jobs WHERE thread=? AND (? IS NULL OR kind=?) LIMIT 1",
                    (thread, kind, kind),
                ).fetchone()
            )

    def sync(self):
        # The caller has committed. An index failure must keep the job durable
        # without falsely reporting a rollback of the authoritative record.
        try:
            self.drain()
        except Exception:
            self.failed = True

    def name(self, slot):
        return f"chronicle-v1-{self.key}-{slot}"

    def connect(self):
        from chromadb import PersistentClient
        from chromadb.config import Settings

        path = self.store.session.cfg.root / "vectors"
        if path.resolve() != path or path.is_symlink() or path.is_junction():
            raise PermissionError("Unexpected vector directory")
        path.mkdir(exist_ok=True, mode=0o700)
        if any(p.is_symlink() or p.is_junction() for p in path.rglob("*")):
            raise PermissionError("Unexpected linked index file")
        self.client = PersistentClient(
            path=str(path), settings=Settings(anonymized_telemetry=False)
        )

    def create(self, name):
        return self.client.create_collection(
            name,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine", "num_threads": 1}},
        )

    def discard(self, slot):
        name = self.name(slot)
        if any(c.name == name for c in self.client.list_collections()):
            self.client.delete_collection(name)

    def inventory(self, db):
        return db.execute("""SELECT thread,'document' kind,version,passages FROM documents
            UNION ALL SELECT thread,'note',version,1 FROM archive_notes""").fetchall()

    def reconcile(self, sources, revision):
        # A restored SQLite snapshot can already contain pending jobs. Fill in
        # *all* missing live versions while retaining their original tickets.
        actual = set(self.collection.get(include=[])["ids"])
        missing = []
        for source in sources:
            thread, kind, version, count = source
            if any(
                vector_id(self.scope(thread), kind, version, i) not in actual
                for i in range(count)
            ):
                missing.append((thread, kind, version))
        if not missing:
            return
        with self.store.transaction(sync=False) as db:
            if (
                db.execute("SELECT revision FROM vector_state").fetchone()[0]
                != revision
            ):
                raise operations.Expired
            db.executemany(
                """INSERT OR IGNORE INTO vector_jobs
                VALUES(?,?,?,'put',hex(randomblob(16)))""",
                missing,
            )

    def drain(self):
        with control.acquire(self.lock):
            if self.closed:
                raise Pending("Closed index")
            with self.store.transaction(read_only=True) as db:
                active, revision = db.execute(
                    "SELECT active,revision FROM vector_state"
                ).fetchone()
                jobs = db.execute(
                    "SELECT * FROM vector_jobs ORDER BY action='drop' DESC,rowid"
                ).fetchall()
                sources = (
                    self.inventory(db)
                    if self.collection is None
                    or self.failed
                    or any(j["action"] == "rebuild" for j in jobs)
                    else None
                )
            if self.client is None:
                if (
                    not jobs
                    and not sources
                    and not (self.store.session.cfg.root / "vectors").exists()
                ):
                    self.failed = False
                    return
                self.connect()
            inactive = "b" if active == "a" else "a"
            if self.collection is None:
                names = {c.name for c in self.client.list_collections()}
                if self.name(active) in names:
                    collection = self.client.get_collection(
                        self.name(active), embedding_function=None
                    )
                    if collection.configuration["hnsw"]["space"] != "cosine":
                        raise Pending("Incompatible index configuration")
                    self.collection = collection
                else:
                    self.collection = self.create(self.name(active))
            if sources is not None:
                self.discard(inactive)
                self.reconcile(sources, revision)
                with self.store.transaction(read_only=True) as db:
                    jobs = db.execute(
                        "SELECT * FROM vector_jobs ORDER BY action='drop' DESC,rowid"
                    ).fetchall()
                    if (
                        db.execute("SELECT revision FROM vector_state").fetchone()[0]
                        != revision
                    ):
                        raise operations.Expired
            if any(j["action"] == "rebuild" for j in jobs):
                self.rebuild(sources, inactive, revision)
            else:
                for job in jobs:
                    control.check()
                    try:
                        self.apply(job)
                    except (InterruptedError, TimeoutError):
                        raise
                    except Exception:
                        # An unembeddable note must not strand unrelated deletions.
                        continue
                    self.ack(job)
                if sources is not None:
                    with self.store.transaction(read_only=True) as db:
                        changed = (
                            db.execute("SELECT revision FROM vector_state").fetchone()[
                                0
                            ]
                            != revision
                        )
                        pending = db.execute(
                            "SELECT 1 FROM vector_jobs LIMIT 1"
                        ).fetchone()
                    if (
                        not changed
                        and not pending
                        and not self.matches(self.collection, sources)
                    ):
                        self.rebuild(sources, inactive, revision)
            self.failed = False

    def matches(self, collection, sources):
        expected = {
            vector_id(self.scope(row["thread"]), row["kind"], row["version"], pos)
            for row in sources
            for pos in range(row["passages"])
        }
        return (
            collection.count() == len(expected)
            and set(collection.get(include=[])["ids"]) == expected
        )

    def entries(self, row):
        kind, thread, version = row["kind"], row["thread"], row["version"]
        scope = self.scope(thread)
        with self.store.transaction(read_only=True) as db:
            if kind == "document":
                source = db.execute(
                    """SELECT model,signature,chunks,embeddings,passages,original,digest
                    FROM documents WHERE thread=? AND version=?""",
                    (thread, version),
                ).fetchone()
            else:
                source = db.execute(
                    "SELECT body FROM archive_notes WHERE thread=? AND version=?",
                    (thread, version),
                ).fetchone()
        if not source:
            raise operations.Expired
        if kind == "document":
            if (
                sha256(source["original"]).hexdigest() != source["digest"]
                or len(json.loads(source["chunks"])) != source["passages"]
            ):
                raise Pending("Source verification failed")
            matrix = indexing.unpack(source, source["passages"])
        else:
            from src.retrieval.documents import encode

            matrix = encode(self.store.session.cfg, [source["body"]])
        return [
            (
                vector_id(scope, kind, version, i),
                dict(scope=scope, kind=kind, version=version, span=i),
                vector,
            )
            for i, vector in enumerate(matrix)
        ]

    def verify(self, collection, batch):
        expected = {key: (metadata, vector) for key, metadata, vector in batch}
        saved = collection.get(ids=list(expected), include=["embeddings", "metadatas"])
        if set(saved["ids"]) != set(expected):
            raise Pending("Missing vectors")
        for key, meta, vector in zip(
            saved["ids"], saved["metadatas"], saved["embeddings"], strict=True
        ):
            metadata, target = expected[key]
            if meta != metadata or not np.allclose(vector, target, atol=1e-5):
                raise Pending("Vector verification failed")

    def put(self, collection, row):
        for batch in batches(self.entries(row)):
            control.check()
            ids, metadata, embeddings = zip(*batch)
            collection.upsert(
                ids=list(ids),
                metadatas=list(metadata),
                embeddings=np.asarray(embeddings),
            )
            self.verify(collection, batch)

    def apply(self, job):
        if job["action"] == "drop":
            where = {
                "$and": [
                    {"scope": self.scope(job["thread"])},
                    {"kind": job["kind"]},
                    {"version": job["version"]},
                ]
            }
            self.collection.delete(where=where)
            if self.collection.get(where=where, include=[])["ids"]:
                raise Pending("Deletion incomplete")
        else:
            self.put(self.collection, job)

    def ack(self, job):
        with self.store.transaction(sync=False) as db:
            db.execute("DELETE FROM vector_jobs WHERE ticket=?", (job["ticket"],))

    def rebuild(self, sources, slot, revision):
        # The previous collection stays current until all proposed records pass.
        self.discard(slot)
        staged = self.create(self.name(slot))
        for source in sources:
            self.put(staged, source)
        if not self.matches(staged, sources):
            raise Pending("Incomplete staged index")
        with self.store.transaction(sync=False) as db:
            if not db.execute(
                "UPDATE vector_state SET active=? WHERE revision=?", (slot, revision)
            ).rowcount:
                raise operations.Expired
            db.execute("DELETE FROM vector_jobs")
        self.collection = staged
        self.discard("a" if slot == "b" else "b")

    def query(self, session, query, k, versions, kinds=("document",)):
        if current(session) is not self or not versions:
            raise Pending("Missing index scope")
        scope = self.scope(session.thread)
        filters = [
            {"scope": scope},
            {"kind": {"$in": list(kinds)}},
            {"version": {"$in": list(versions)}},
        ]
        with control.acquire(self.lock):
            if self.collection is None or any(
                self.pending(session.thread, kind) for kind in kinds
            ):
                raise Pending("Index unavailable")
            results = self.collection.query(
                query_embeddings=[query.tolist()],
                n_results=k,
                where={"$and": filters},
                include=["distances", "metadatas"],
            )
            hits = []
            for key, meta, distance in zip(
                results["ids"][0],
                results["metadatas"][0],
                results["distances"][0],
                strict=True,
            ):
                kind, version, pos = meta["kind"], meta["version"], meta["span"]
                if (
                    meta["scope"] != scope
                    or kind not in kinds
                    or version not in versions
                    or key != vector_id(scope, kind, version, pos)
                    or not np.isfinite(distance)
                ):
                    raise Pending("Invalid index result")
                hits.append((kind, version, pos, 1 - float(distance)))
            return hits
