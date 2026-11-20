"""Only the backend constructs search scopes and resolves text from live rows."""

from typing import Any
from json import loads

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langsmith import tracing_context
from pydantic import Field

from src.agent import control
from src.storage import operations
from src.retrieval import evidence, reranking, vectors
from src.retrieval.documents import CUTOFF


class LocalRetriever(BaseRetriever):
    library: Any = Field(exclude=True, repr=False)
    selection: tuple[str, ...] = ()
    pins: dict[str, str] = Field(default_factory=dict)
    notes: bool = False
    k: int
    offset: int
    cutoff: float

    def _get_relevant_documents(self, query, *, run_manager):
        docs = self.library
        session = docs.session
        trace = docs.trace
        trace.update(backend="chroma", retriever_calls=1, chroma_queries=0, eligible=0)
        index = vectors.current(session)
        kinds = ("document", "note") if self.notes else ("document",)
        if index and any(index.pending(session.thread, kind) for kind in kinds):
            raise vectors.Pending("Index pending")
        with docs.store.transaction(read_only=True) as db:
            manifest = {
                row["version"]: dict(row)
                for row in db.execute(
                    "SELECT name,version,source_id,passages FROM documents WHERE thread=? ORDER BY name",
                    (session.thread,),
                )
                if not self.selection or row["name"] in self.selection
            }
            names = {r["name"]: key for key, r in manifest.items()}
            if set(self.selection) - names.keys() or any(
                names.get(name) != version for name, version in self.pins.items()
            ):
                raise operations.Expired
            notes = (
                {
                    row["version"]: row["id"]
                    for row in db.execute(
                        "SELECT version,id FROM archive_notes WHERE thread=?",
                        (session.thread,),
                    )
                }
                if self.notes
                else {}
            )
            if not manifest and not notes:
                return []
            token = operations.revision(db, session)
        if not index:
            raise vectors.Pending("A persistent index owner is required")
        total = sum(row["passages"] for row in manifest.values()) + len(notes)
        enable = session.cfg.rerank
        begin = self.offset
        end = self.offset + self.k
        if enable:
            begin -= begin % reranking.POOL
            end += -end % reranking.POOL
        target = min(total, end)
        amount = min(total, max(16, target + 1))
        q = docs.vectors([query])[0]
        while True:
            control.check()
            trace["chroma_queries"] += 1
            hits = index.query(
                session, q, amount, tuple(manifest) + tuple(notes), kinds
            )
            if len(hits) < min(target, amount):
                raise vectors.Pending("Incomplete index results")
            # Include ties at the page boundary so their order cannot depend
            # on HNSW's choice of the last candidate.
            hits.sort(key=lambda hit: (-hit[3], hit[0], hit[1], hit[2]))
            if (
                amount >= total
                or len(hits) < amount
                or hits[target - 1][3] != hits[-1][3]
            ):
                break
            amount = min(total, amount * 2)
        if total > self.offset + self.k:
            trace["next_offset"] = self.offset + self.k
        control.check()
        result = []
        raw = []
        # Only the default document search can recover literal evidence.
        # Keep custom calibration runs, archive notes and cosine-only mode exact.
        phrases = (
            evidence.lookup_phrases(query)
            if enable and not self.notes and self.cutoff == CUTOFF and begin == 0
            else ()
        )
        lexical = []
        with docs.store.transaction(read_only=True) as db:
            operations.require(db, session, token)
            if any(index.pending(session.thread, kind) for kind in kinds):
                raise vectors.Pending("Index changed")
            for kind, version, pos, score in hits[begin:target]:
                if kind == "document":
                    row = manifest.get(version)
                    if not row or not 0 <= pos < row["passages"]:
                        raise operations.Expired
                    key = f"{version}.{pos}"
                    data = db.execute(
                        """SELECT json_extract(chunks,?) FROM documents WHERE
                        thread=? AND name=? AND version=? AND source_id=?""",
                        (
                            f"$[{pos}]",
                            session.thread,
                            row["name"],
                            version,
                            row["source_id"],
                        ),
                    ).fetchone()
                    if not data or not data[0]:
                        raise operations.Expired
                    part = loads(data[0])
                    metadata = dict(
                        page=part["page"],
                        source=row["name"],
                        source_id=row["source_id"],
                        position=pos,
                    )
                    text = part["text"]
                else:
                    key = notes.get(version)
                    data = db.execute(
                        """SELECT body,author,created FROM archive_notes
                        WHERE thread=? AND version=? AND id=?""",
                        (session.thread, version, key),
                    ).fetchone()
                    if not data or pos != 0:
                        raise operations.Expired
                    text = data["body"]
                    metadata = dict(author=data["author"], created=data["created"])
                raw.append((key, score))
                if score < self.cutoff:
                    if (
                        not phrases
                        or len(raw) > reranking.POOL
                        or not evidence.phrase_match(phrases, text)
                    ):
                        continue
                    lexical.append(key)
                result.append(
                    Document(
                        id=key,
                        page_content=text,
                        metadata=dict(
                            **metadata, kind=kind, version=version, score=score
                        ),
                    )
                )
        trace.update(offset=self.offset, cutoff=self.cutoff, eligible=total)
        trace["raw"] = raw
        if enable:
            trace["candidates"] = [doc.id for doc in result]
            if lexical:
                trace["lexical"] = lexical
                if evidence.skills_query(query):
                    query = (
                        "technical skills, programming languages, frameworks and tools"
                    )
            if len(result) <= self.offset + self.k - begin and len(result) < len(raw):
                trace["next_offset"] = None
            result = reranking.rank_page(
                query, result, self.offset - begin, self.k, trace
            )
            # Inference runs outside the read transaction. Revalidate before disclosure.
            with docs.store.transaction(read_only=True) as db:
                operations.require(db, session, token)
                if any(index.pending(session.thread, kind) for kind in kinds):
                    raise vectors.Pending("Index changed during reranking")
        trace["returned"] = [doc.id for doc in result]
        return result


def retrieve(library, query, k, cutoff, only, offset, notes=False):
    retriever = LocalRetriever(
        library=library,
        k=k,
        cutoff=cutoff,
        selection=tuple(only),
        pins=getattr(only, "versions", {}),
        offset=offset,
        notes=notes,
    )
    with tracing_context(enabled=False):
        result = retriever.invoke(query, config={"callbacks": []})
    return [dict(id=doc.id, text=doc.page_content, **doc.metadata) for doc in result]
