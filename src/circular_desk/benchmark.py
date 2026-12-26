"""ViDoRe adapter. Project only approved input columns. Qrels are opened at scoring."""

from io import BytesIO
import random
import statistics
from . import store
from .evaluation import metrics

NAME = "vidore-energy"


def select(rows, config):
    groups = {}
    ids = set()
    for row in rows:
        doc = row["doc_id"]
        cid = row["corpus_id"]
        number = row["page_number_in_doc"]
        if (
            not isinstance(cid, int)
            or cid in ids
            or not isinstance(doc, str)
            or type(number) is not int
        ):
            raise ValueError("Invalid corpus identity")
        ids.add(cid)
        groups.setdefault(doc, []).append((number, cid))
    budget = config["page_budget"]
    chosen = []
    for doc in sorted(groups, key=lambda d: store.digest([config["seed"], d])):
        pages = sorted(groups[doc])
        if budget is not None and len(chosen) + len(pages) > budget:
            continue
        if not config["approved_documents"].get(doc):
            raise ValueError("Missing rights review for " + doc)
        base = config["page_base"]
        if (
            base not in (0, 1)
            or len(set(n for n, _ in pages)) != len(pages)
            or min(pages)[0] < base
        ):
            raise ValueError("Verify numbering against the PDF and set page_base")
        chosen.extend((doc, n, cid) for n, cid in pages)
    if len({r[0] for r in chosen}) < 2:
        raise ValueError("Need at least two whole reports")
    return chosen


def dataset(config, part, columns):
    from datasets import get_dataset_split_names, load_dataset

    kwargs = dict(path=config["dataset"], revision=config["revision"])
    splits = get_dataset_split_names(config_name=part, **kwargs)
    if len(splits) != 1:
        raise ValueError(f"Review split selection for {part}: {splits}")
    ds = load_dataset(name=part, split=splits[0], **kwargs)
    if not set(columns) <= set(ds.column_names):
        raise ValueError("Dataset schema mismatch")
    return ds.select_columns(columns)


def prepare(config):
    if (
        config["dataset"] != "vidore/vidore_v3_energy"
        or config["revision"] != "0f6e77a3f73911e7c7834835391229d2a623e8c0"
    ):
        raise ValueError("Review changed dataset or revision")
    if not config["approved_documents"] or config["page_base"] not in (0, 1):
        raise ValueError(
            "Review individual source rights and PDF numbering in configs/evaluation.yaml first"
        )
    base = store.folder(NAME)
    corpus = dataset(
        config, "corpus", ["doc_id", "page_number_in_doc", "corpus_id", "image"]
    )
    meta = corpus.remove_columns("image")
    chosen = select(meta, config)
    by_id = {r["corpus_id"]: i for i, r in enumerate(meta)}
    queries = {}
    for r in dataset(config, "queries", ["query_id", "language", "query"]):
        if r["language"] != config["language"]:
            continue
        key = str(r["query_id"])
        if key in queries or not r["query"].strip():
            raise ValueError("Missing query or language collision")
        queries[key] = r["query"]
    if not queries:
        raise ValueError("Verify query language code on this revision")
    freeze = dict(
        config=config, ids=[c for _, _, c in chosen], queries=queries, total=len(meta)
    )
    target = base / "freeze.json"
    if target.exists() and store.get(target) != freeze:
        raise ValueError("Frozen inputs differ. Archive the existing collection first.")
    store.put(target, freeze)
    pages = {}
    docs = {}
    for doc, n, cid in chosen:
        did = store.digest([config["revision"], doc])
        docs[did] = dict(
            doc_id=did,
            title=doc,
            rights_note=config["approved_documents"][doc],
            edition=config["revision"],
        )
        im = corpus[by_id[cid]]["image"]
        if im.width * im.height > 16000000:
            raise ValueError("Image exceeds pixel limit")
        buf = BytesIO()
        im.convert("RGB").save(buf, "PNG")
        raw = buf.getvalue()
        sha = store.digest(raw)
        path = store.ART / "pages" / sha / "page.png"
        store.put(path, raw)
        i = n - config["page_base"]
        pages[str(cid)] = dict(
            page_id=str(cid),
            doc_id=did,
            pdf_index_0=i,
            display_page_1=i + 1,
            benchmark_corpus_id=cid,
            printed_label=None,
            image_path=str(path.relative_to(store.ART)),
            image_sha256=sha,
            width=im.width,
            height=im.height,
            rotation=0,
            status="succeeded",
        )
    body = dict(
        schema=1,
        state="finished",
        collection_id=NAME,
        documents=docs,
        pages=pages,
        failures=[],
        freeze_hash=store.digest(freeze),
    )
    store.put(
        base / "manifest.json",
        dict(body, manifest_hash=store.digest(body), updated=store.now()),
    )


def eligibility(queries, ids, qrels):
    pool = set(map(str, ids))
    labels = {k: {} for k in queries}
    for r in qrels:
        k = str(r["query_id"])
        if k not in labels:
            continue
        p = str(r["corpus_id"])
        grade = r["score"]
        if grade not in (1, 2) or labels[k].get(p, grade) != grade:
            raise ValueError("Invalid relevance")
        labels[k][p] = grade
    return {k: v for k, v in labels.items() if v and v.keys() <= pool}


def paired(a, b):
    if not a or a.keys() != b.keys():
        raise ValueError("Unpaired predictions")
    delta = [b[k] - a[k] for k in sorted(a)]
    result = dict(n=len(delta), difference_pp=100 * statistics.mean(delta))
    if len(delta) >= 20:
        rng = random.Random(42)
        dist = sorted(
            100 * statistics.mean(rng.choices(delta, k=len(delta))) for _ in range(2000)
        )
        result["interval95_pp"] = [dist[49], dist[1949]]
    return result


def score(d, preds, lock):
    freeze = store.get(d / "freeze.json")
    if store.digest(freeze) != lock["freeze_hash"]:
        raise ValueError("Modified frozen sample")
    labels = eligibility(
        freeze["queries"],
        freeze["ids"],
        dataset(freeze["config"], "qrels", ["query_id", "corpus_id", "score"]),
    )
    if not labels:
        raise ValueError("No eligible queries. Review sample size.")
    results = {}
    recalls = {}
    for v in lock["variants"]:
        rows = [r for r in preds if r["variant"] == v]
        if sorted(r["query_id"] for r in rows) != sorted(freeze["queries"]):
            raise ValueError("Unpaired predictions")
        scores = {
            r["query_id"]: metrics(r["ranked_page_ids"], labels[r["query_id"]])
            for r in rows
            if r["query_id"] in labels
        }
        recalls[v] = {k: s["recall5"] for k, s in scores.items()}
        results[v] = {
            key: statistics.mean(s[key] for s in scores.values())
            for key in ["recall5", "hit5", "mrr10", "ndcg10"]
        }
    comparisons = {
        b + "-" + a: paired(recalls[a], recalls[b])
        for a, b in [("A", "B"), ("B", "C"), ("C", "D")]
        if a in recalls and b in recalls
    }
    store.put(
        d / "metrics.json",
        dict(
            coverage=lock["coverage"],
            eligible=len(labels),
            excluded=len(freeze["queries"]) - len(labels),
            pages=len(freeze["ids"]),
            total=freeze["total"],
            systems=results,
            comparisons=comparisons,
        ),
    )
