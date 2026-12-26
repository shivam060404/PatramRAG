"""Param 2 runs separately so Patram and embedding weights never need to coexist."""

from time import perf_counter
import numpy as np
from . import store
from .snapshots import snapshot, EMBEDDING
from .worker import launch
from .service import fuse

INSTRUCTION = "Retrieve text based on user query."


def validate(vectors, rows, dim=None):
    if (
        vectors.ndim != 2
        or vectors.shape[0] != rows
        or not rows
        or vectors.dtype != np.float32
        or (dim and vectors.shape[1] != dim)
    ):
        raise ValueError("Embedding shape or dtype mismatch")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Invalid embedding norms")


def execute(name, mode, key):
    import torch
    from transformers import AutoTokenizer, AutoModel

    root = snapshot(EMBEDDING)
    base = store.folder(name)
    ix = store.get(base / "C.json")
    tok = AutoTokenizer.from_pretrained(
        str(root), trust_remote_code=True, local_files_only=True
    )
    model = (
        AutoModel.from_pretrained(
            str(root),
            trust_remote_code=True,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.bfloat16,
        )
        .to("cuda")
        .eval()
    )
    with torch.inference_mode():
        if mode == "docs":
            texts = [b["text"] for b in ix["blocks"]]
            vec = np.concatenate(
                [
                    model.encode(texts[i : i + 8], tok).cpu().numpy()
                    for i in range(0, len(texts), 8)
                ]
            )
            validate(vec, len(texts))
            raw = vec.tobytes()
            meta = dict(
                collection=name,
                index=ix["checksum"],
                revision=root.name,
                query_instruction=INSTRUCTION,
                doc_instruction=None,
                dimension=vec.shape[1],
                sha=store.digest(raw),
            )
            store.put(base / "D.f32", raw)
            store.put(base / "D.meta.json", meta)
        elif mode == "queries":
            questions = store.get(base / "queries" / (key + ".json"))
            if key != store.digest([questions, root.name, INSTRUCTION]):
                raise ValueError("Query batch key mismatch")
            for i in range(0, len(questions), 8):
                batch = questions[i : i + 8]
                vec = model.encode(batch, tok, instruction=INSTRUCTION).cpu().numpy()
                validate(vec, len(batch))
                for question, vector in zip(batch, vec, strict=True):
                    store.put(query_path(base, question, root.name), vector.tolist())
        else:
            raise ValueError("Unknown embedding task")


def hybrid(blocks, vectors, query, sparse):
    validate(vectors, len(blocks))
    validate(query, 1, vectors.shape[1])
    scores = vectors @ query[0]
    dense = {}
    for i in np.argsort(-scores, kind="stable")[:50]:
        b = blocks[i]
        group = dense.setdefault(b["page_id"], [])
        if len(group) < 2:
            group.append(b)
    sr = {p: i for i, p in enumerate(sparse, 1)}
    dr = {p: i for i, p in enumerate(dense, 1)}
    result = {}
    for p in fuse(sparse, dense)[:10]:
        group = sparse.get(p, {}).get("blocks", []) + dense.get(p, [])
        result[p] = dict(
            blocks=list({b["block_id"]: b for b in group}.values())[:2],
            score=sum(1 / (60 + c[p]) for c in [sr, dr] if p in c),
            sparse_rank=sr.get(p),
            dense_rank=dr.get(p),
        )
    return result


def query_path(base, question, rev):
    return base / "queries" / store.digest([question, rev, INSTRUCTION]) / "vector.json"


def prepare_queries(name, questions):
    start = perf_counter()
    base = store.folder(name)
    rev = store.get(store.ART / "review/revisions.json")[EMBEDDING]
    unique = list(dict.fromkeys(questions))
    pending = [q for q in unique if not query_path(base, q, rev).exists()]
    if pending:
        key = store.digest([pending, rev, INSTRUCTION])
        store.put(base / "queries" / (key + ".json"), pending)
        launch("dense", name, "queries", key)
        if any(not query_path(base, q, rev).is_file() for q in pending):
            raise ValueError("Embedding job left incomplete output")
    return dict(
        revision=rev,
        unique=len(unique),
        hits=len(unique) - len(pending),
        encoded=len(pending),
        batches=(len(pending) + 7) // 8,
        elapsed_ms=round(1000 * (perf_counter() - start), 3),
    )


def search(name, ix, question, sparse):
    base = store.folder(name)
    meta = store.get(base / "D.meta.json")
    rev = store.get(store.ART / "review/revisions.json")[EMBEDDING]
    raw = (base / "D.f32").read_bytes()
    if (
        meta["revision"] != rev
        or meta["collection"] != name
        or meta["index"] != ix["checksum"]
        or meta["query_instruction"] != INSTRUCTION
        or meta["doc_instruction"] is not None
        or meta["sha"] != store.digest(raw)
    ):
        raise ValueError("Stale embeddings")
    matrix = np.frombuffer(raw, dtype=np.float32).reshape(-1, meta["dimension"])
    vector = query_path(base, question, rev)
    cached = vector.exists()
    if not cached:
        prepare_queries(name, [question])
    query = np.asarray([store.get(vector)], dtype=np.float32)
    return hybrid(ix["blocks"], matrix, query, sparse), cached
