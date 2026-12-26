import json
import math
import statistics

from . import service, store


def metrics(ranking, gold):
    pos = {p: g for p, g in gold.items() if g > 0}
    if not pos:
        return None
    rank = list(dict.fromkeys(ranking))[:10]
    hit = set(rank[:5]) & pos.keys()

    def dcg(grades):
        return sum(g / math.log2(i + 2) for i, g in enumerate(grades))

    return dict(
        recall5=len(hit) / len(pos),
        hit5=int(bool(hit)),
        mrr10=next((1 / i for i, p in enumerate(rank, 1) if p in pos), 0),
        ndcg10=dcg([pos.get(p, 0) for p in rank])
        / dcg(sorted(pos.values(), reverse=True)[:10]),
        complete5=int(len(hit) == len(pos)),
    )


def directory(run):
    store.folder(run)
    return store.ART / "runs" / run


def predict(collection, variant, run):
    if collection not in ("demo", "vidore-energy"):
        raise ValueError("Unknown evaluation collection")
    d = directory(run)
    questions = store.get(store.ROOT / "configs/questions.json")
    m = store.manifest(collection)
    freeze = None
    if collection == "vidore-energy":
        freeze = store.get(store.folder(collection) / "freeze.json")
        if store.digest(freeze) != m["freeze_hash"]:
            raise ValueError("Modified sample")
        questions = freeze["queries"]
    variants = variant.split(",")
    if len(set(variants)) != len(variants) or not set(variants) <= set("ABCD"):
        raise ValueError("Invalid variants")
    if d.exists():
        raise ValueError("Run ID already exists")
    indexes = {
        v: service.load_index(collection, "C" if v == "D" else v) for v in variants
    }
    if "D" in variants:
        from .dense import prepare_queries

        embedding_job = prepare_queries(collection, questions.values())
    predictions = [
        dict(query_id=k, **service.ask(collection, v, q, loaded=indexes[v]))
        for v in variants
        for k, q in questions.items()
    ]
    d.mkdir(parents=True, exist_ok=False)
    from .doctor import inspect_host

    store.put(d / "environment.json", inspect_host("cpu"))
    if "D" in variants:
        store.put(d / "embedding_job.json", embedding_job)
        store.put(
            d / "D.meta.json", store.get(store.folder(collection) / "D.meta.json")
        )
    for reader in sorted({service.READERS.get(v, "patram") for v in variants}):
        store.put(
            d / (reader + ".json"),
            store.get(store.folder(collection) / (reader + ".json")),
        )
    store.put(
        d / "latency.csv",
        (
            "variant,query_id,elapsed_ms,model_calls\n"
            + "".join(
                f"{r['variant']},{r['query_id']},{r['elapsed_ms']},{r['model_calls']}\n"
                for r in predictions
            )
        ).encode(),
    )
    store.put(
        d / "failures.jsonl",
        "".join(
            json.dumps(dict(variant=v, page_id=pid)) + "\n"
            for v in variants
            for pid in indexes[v][1].get("failed", [])
        ).encode(),
    )
    if freeze:
        store.put(d / "freeze.json", freeze)
    store.put(d / "manifest.json", m)
    store.put(
        d / "config.lock.yaml",
        dict(
            coverage={
                v: dict(
                    total=len(m["pages"]), failed=len(indexes[v][1].get("failed", []))
                )
                for v in variants
            },
            prompts={
                p.name: store.digest(p.read_bytes())
                for p in (store.ROOT / "prompts").glob("*.md")
            },
            questions=questions,
            variants=variants,
            ranker={
                v: ("BM25 + Param 2 RRF" if v == "D" else "BM25") for v in variants
            },
            freeze_hash=m.get("freeze_hash"),
            indexes={v: indexes[v][1]["checksum"] for v in variants},
        ),
    )
    store.put(
        d / "predictions.jsonl",
        "".join(json.dumps(r) + "\n" for r in predictions).encode(),
    )


def score(run):
    d = directory(run)
    if (d / "metrics.json").exists():
        raise ValueError("Already scored. Use a fresh run ID.")
    m = store.get(d / "manifest.json")
    preds = [
        json.loads(line) for line in (d / "predictions.jsonl").read_text().splitlines()
    ]
    if m["collection_id"] == "vidore-energy":
        from .benchmark import score as public_score

        return public_score(d, preds, store.get(d / "config.lock.yaml"))
    pages = {
        m["documents"][p["doc_id"]]["title"] + ":" + str(p["display_page_1"]): pid
        for pid, p in m["pages"].items()
    }
    gold = store.get(store.ROOT / "tests/gold.json")
    summary = {}
    for v in store.get(d / "config.lock.yaml")["variants"]:
        rows = [p for p in preds if p["variant"] == v]
        if sorted(p["query_id"] for p in rows) != sorted(gold):
            raise ValueError("Unpaired queries")
        scores = []
        failures = []
        for p in rows:
            key = p["query_id"]
            status, refs, substring = gold[key]
            ids = {pages[x]: 1 for x in refs}
            s = metrics(p["ranked_page_ids"], ids)
            if s:
                scores.append(s)
            if (
                status != p["status"]
                or substring not in p["answer"]
                or set(ids) != {c["page_id"] for c in p["citations"]}
            ):
                failures.append(key)
        summary[v] = dict(
            n=len(rows),
            eligible=len(scores),
            failures=failures,
            median_ms=statistics.median(r["elapsed_ms"] for r in rows),
            **{k: statistics.mean(s[k] for s in scores) for k in scores[0]},
        )
    store.put(d / "metrics.json", summary)
    print(summary)


def report(run):
    d = directory(run)
    results = store.get(d / "metrics.json")
    if "systems" in results:
        freeze = store.get(d / "freeze.json")
        config = freeze["config"]
        lines = [
            "# ViDoRe V3 Energy",
            f"Revision {config['revision']} · {config['language']} queries over French pages · {results['pages']}/{results['total']} pages · {results['eligible']} eligible · {results['excluded']} excluded",
            "Only queries with all positive pages inside the frozen pool qualify. Linear nDCG gains. Paired differences use percentage points.",
            "```json",
            json.dumps(results, indent=2),
            "```",
        ]
        store.put(d / "report.md", "\n".join(lines).encode())
        print("\n".join(lines))
        return
    lines = [
        "# Synthetic development checks",
        "",
        "Ten pages, three invented documents. No public benchmark or visual checks.",
        "",
    ]
    for v, r in results.items():
        lines.extend(
            [
                f"## {v} · BM25" + (" + Param 2 RRF" if v == "D" else ""),
                f"Recall@5 averaged {r['recall5']:.3f} across {r['eligible']} positive questions. {r['n'] - len(r['failures'])}/{r['n']} passed status, expected text fragment and page checks.",
                f"Failed cases — {', '.join(r['failures']) or 'none'}",
            ]
        )
    store.put(d / "report.md", "\n".join(lines).encode())
    print((d / "report.md").read_text())
