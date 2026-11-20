"""Local query/passage scoring. Only the explicit preparation step uses HTTP."""

from functools import lru_cache
import hashlib
import os
from pathlib import Path
import tempfile
import threading

import numpy as np

from src.agent import control


MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
CACHE = Path.home() / ".cache" / "chronicle" / MODEL.split("/")[1] / REVISION
FILES = {
    "tokenizer.json": (
        711396,
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    "onnx/model.onnx": (
        91011230,
        "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
    ),
}
POOL = 20
PAGE = 5
LOCK = threading.Lock()


def valid(path, size, digest):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def prepare():
    import httpx

    CACHE.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in FILES.items():
        target = CACHE / Path(name).name
        if valid(target, size, digest):
            continue
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            tmp = Path(folder) / target.name
            try:
                with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
                    r.raise_for_status()
                    with tmp.open("xb") as out:
                        for chunk in r.iter_bytes():
                            if out.tell() + len(chunk) > size:
                                raise RuntimeError("Unexpected cross-encoder file size")
                            out.write(chunk)
            except httpx.HTTPError:
                raise RuntimeError(
                    "Cannot download the pinned reranker. Retry prepare."
                ) from None
            if not valid(tmp, size, digest):
                raise RuntimeError("Cross-encoder file failed integrity verification")
            os.replace(tmp, target)
    probe()


@lru_cache(maxsize=1)
def load(root, stamps):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    for name, info in FILES.items():
        if not valid(root / Path(name).name, *info):
            raise ValueError("Invalid cross-encoder assets")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    model = ort.InferenceSession(
        str(root / "model.onnx"), options, providers=["CPUExecutionProvider"]
    )
    return tokenizer, model


def run_batch(query, texts):
    from src.retrieval.documents import EncoderUnavailable

    try:
        stats = [(CACHE / Path(n).name).stat() for n in FILES]
        tokenizer, model = load(
            CACHE, tuple((s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in stats)
        )
        pairs = tokenizer.encode_batch([(query, text) for text in texts])
        inputs = {
            "input_ids": [p.ids for p in pairs],
            "attention_mask": [p.attention_mask for p in pairs],
            "token_type_ids": [p.type_ids for p in pairs],
        }
        feed = {
            i.name: np.asarray(inputs[i.name], dtype=np.int64)
            for i in model.get_inputs()
        }
        scores = model.run(None, feed)[0]
        if scores.shape != (len(texts), 1) or not np.isfinite(scores).all():
            raise ValueError("Invalid cross-encoder output")
        return scores[:, 0].tolist()
    except Exception:
        raise EncoderUnavailable(
            "Check the local reranker with python app.py prepare"
        ) from None


def score(query, texts):
    """Return unbounded relevance logits, never cosine scores or probabilities."""
    result = []
    with control.acquire(LOCK):
        for start in range(0, len(texts), 4):
            control.check()
            result.extend(run_batch(query, texts[start : start + 4]))
            control.check()
    return result


def probe():
    from src.core.health import Unavailable
    from src.retrieval.documents import EncoderUnavailable

    try:
        values = score("What color is the car?", ["A blue car.", "Train timetable."])
    except EncoderUnavailable:
        raise Unavailable(
            "Run python app.py prepare to install the local reranker."
        ) from None
    if values[0] <= values[1]:
        raise Unavailable("Unexpected cross-encoder ranking.")


def rank_page(query, docs, offset, k, trace):
    """Rank complete, fixed candidate pools before slicing, including on follow-ups."""
    logits = score(query, [doc.page_content for doc in docs])
    combined = list(zip(docs, logits, strict=True))
    ordered = []
    for start in range(0, len(combined), POOL):
        # Stable sort preserves cosine order and deterministic tie-breaking.
        ordered.extend(sorted(combined[start : start + POOL], key=lambda x: -x[1]))
    trace["reranker"] = MODEL
    trace["ranked"] = [(doc.id, logit) for doc, logit in ordered]
    return [doc for doc, _ in ordered[offset : offset + k]]
