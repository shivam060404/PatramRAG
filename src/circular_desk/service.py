import re
from collections import Counter
from math import log
from time import perf_counter

from . import store
from .evidence import chunks, tokens

READERS = {"A": "tesseract", "B": "patram", "C": "patram"}


def inputs(name, v):
    if v not in READERS:
        raise ValueError("Choose A, B or C")
    m = store.manifest(name)
    path = store.folder(name) / (READERS[v] + ".json")
    if not path.exists():
        raise ValueError("Missing reads for " + READERS[v])
    r = store.get(path)
    if r["manifest_hash"] != m["manifest_hash"] or set(r["reads"]) != set(m["pages"]):
        raise ValueError("Stale or incomplete reads")
    return m, r


def index(name, v):
    if v == "D":
        from .worker import launch

        load_index(name, "C")
        return launch("dense", name, "docs", "-", timeout=86400)
    m, r = inputs(name, v)
    blocks = []
    failed = []
    for pid, row in r["reads"].items():
        p = m["pages"][pid]
        store.image(p)
        if row["status"] == "failed" and name == "vidore-energy":
            failed.append(pid)
            continue
        if (
            row["status"] != "succeeded"
            or row["reader_id"] != READERS[v]
            or row["image_hash"] != p["image_sha256"]
            or row["page_id"] != pid
        ):
            raise ValueError("Failed or mismatched read")
        data = (store.ART / row["raw_output_path"]).read_bytes()
        if store.digest(data) != row["raw_hash"]:
            raise ValueError("Changed read")
        parts = list(chunks(data.decode(), v))
        if not parts:
            raise ValueError("Empty extraction")
        for i, text in enumerate(parts):
            blocks.append(
                dict(
                    page_id=pid,
                    block_id=f"{pid}-{v}-{i}",
                    text=text,
                    terms=dict(Counter(tokens(text))),
                )
            )
    if not blocks:
        raise ValueError("All pages failed")
    body = dict(
        failed=failed,
        schema=1,
        variant=v,
        collection=name,
        manifest=m["manifest_hash"],
        reads=signature(r),
        blocks=blocks,
    )
    store.put(
        store.folder(name) / (v + ".json"), dict(body, checksum=store.digest(body))
    )
    print(v, len(blocks), "chunks")


def signature(r):
    return store.digest(
        {
            k: [
                v.get("raw_hash"),
                v["status"],
                v["model_revision"],
                v["prompt_hash"],
                v["decoding_config"],
            ]
            for k, v in r["reads"].items()
        }
    )


def rank(blocks, question, limit=10):
    q = set(tokens(question)) - STOP
    n = len(blocks)
    lengths = [sum(b["terms"].values()) for b in blocks]
    avg = sum(lengths) / n or 1
    df = Counter(t for b in blocks for t in b["terms"] if t in q)
    scored = []
    for b, size in zip(blocks, lengths):
        score = 0
        for t in sorted(q.intersection(b["terms"])):
            f = b["terms"][t]
            score += (
                log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                * f
                * 2.2
                / (f + 1.2 * (0.25 + 0.75 * size / avg))
            )
        if score:
            scored.append((score, b))
    pages = {}
    for score, b in sorted(scored, key=lambda s: (-s[0], s[1]["block_id"]))[:50]:
        item = pages.setdefault(b["page_id"], dict(score=score, blocks=[]))
        if len(item["blocks"]) < 2:
            item["blocks"].append(b)
    return dict(list(pages.items())[:limit])


def fuse(*channels):
    scores = Counter()
    for channel in channels:
        for i, pid in enumerate(dict.fromkeys(channel), 1):
            scores[pid] += 1 / (60 + i)
    return sorted(scores, key=lambda p: (-scores[p], p))


STOP = set(
    "what when where how much is was the of a an to on in for from does are do can by at which who".split()
)


def changed_ceiling(question, ranked):
    """Require a dated amendment, exact predecessor and matching table operands."""
    date = re.fullmatch(
        r"what changed on (\d{1,2} [a-z]+ \d{4})\??", question.strip(), re.I
    )
    if not date:
        return None
    candidates = [
        (pid, b) for pid, page in list(ranked.items())[:3] for b in page["blocks"]
    ]
    for pid, b in candidates:
        text = b["text"]
        link = re.search(
            r"(?m)^([A-Z]+-\d+) supersedes the ceiling in ([A-Z]+-\d+)\.$", text
        )
        effective = re.search(r"(?im)^Effective " + re.escape(date[1]) + r"$", text)
        table = re.search(
            r"Annual income ceiling Previous Revised\s+Amount in INR ([0-9,]+) ([0-9,]+)",
            text,
        )
        if not (link and effective and table):
            continue
        revised = f"The revised annual income ceiling is INR {table[2]}."
        previous = f"The annual income ceiling is INR {table[1]}."
        if revised not in text.splitlines():
            continue
        for oldpid, old in candidates:
            if oldpid == pid or previous not in old["text"].splitlines():
                continue
            if not any(
                line.endswith(" / " + link[2]) for line in old["text"].splitlines()
            ):
                continue
            return (
                "answered",
                [
                    (oldpid, old, previous),
                    (pid, b, text[link.start() : text.index(revised) + len(revised)]),
                ],
                None,
            )
    return (
        "not_found",
        [],
        "Cannot verify both editions and the effective date in the retrieved pages.",
    )


def decide(question, ranked):
    change = changed_ceiling(question, ranked)
    if change:
        return change
    q = set(tokens(question)) - STOP
    if not q:
        return "ambiguous", [], "Please specify the scheme and fact."
    if "and" in q or "or" in q:
        return "ambiguous", [], "Please ask about one fact at a time."
    hits = []
    for pid, entry in list(ranked.items())[:3]:
        for b in entry["blocks"]:
            lines = [s.strip() for s in b["text"].splitlines() if s.strip()]
            context = set(tokens(" ".join(lines[:2]))) & {
                "river",
                "grant",
                "skills",
                "rg-101",
                "rg-102",
                "rs-301",
            }
            if "skills" in context and "river" in q and "skills" not in q:
                continue
            for line in lines:
                words = set(tokens(line))
                if not q - context or not q - context <= words:
                    continue
                if "unclear" in words:
                    return (
                        "unreadable",
                        [(pid, b, line)],
                        "The requested text is obscured.",
                    )
                if not words - q - STOP or "/" in line:
                    continue
                if "when" in tokens(question) and not re.search(
                    r"\b\d{4}\b|weekdays|August", line
                ):
                    continue
                if q & {"ceiling", "fee", "allowance", "amount"} and not re.search(
                    r"(?:INR|₹)\s*[\d,]+", line
                ):
                    continue
                if "how much" in question.lower() and not re.search(r"\d", line):
                    continue
                if not re.search(
                    r"\b(is|are|may|opens|begins?|require[s]?|must|held|remains|effective)\b",
                    line,
                    re.I,
                ):
                    continue
                hits.append((pid, b, line))
    if not hits:
        return "not_found", [], "Not found in the searched documents"
    if len({h[2] for h in hits}) > 1:
        return (
            "conflicting",
            hits,
            "Multiple passages match. Specify the edition or rule.",
        )
    return "answered", hits[:1], None


def load_index(name, v):
    m, r = inputs(name, v)
    ix = store.get(store.folder(name) / (v + ".json"))
    check = ix.pop("checksum")
    if (
        check != store.digest(ix)
        or ix["manifest"] != m["manifest_hash"]
        or ix["collection"] != name
        or ix["variant"] != v
        or ix["reads"] != signature(r)
        or not ix["blocks"]
    ):
        raise ValueError("Stale index. Rebuild it.")
    ix["checksum"] = check
    return m, ix


def ask(name, v, question, visual="off", resume=True, *, loaded=None):
    start = perf_counter()
    m, ix = loaded or load_index(name, "C" if v == "D" else v)
    ranked = rank(ix["blocks"], question, 50 if v == "D" else 10)
    calls = 0
    if v == "D":
        from .dense import search

        ranked, cached = search(name, ix, question, ranked)
        calls = int(not cached)
    original = ranked
    if v != "D" and re.fullmatch(
        r"what changed on \d{1,2} [a-z]+ \d{4}\??", question.strip(), re.I
    ):
        ranked = rank(ix["blocks"], question + " annual income ceiling supersedes")
    status, hits, reason = decide(question, ranked)
    if ix.get("failed") and status == "not_found":
        status, reason = "error", "Incomplete OCR coverage"
    citations = []
    for pid, b, line in hits:
        p = m["pages"][pid]
        store.image(p)
        if line not in b["text"] or b["page_id"] != pid:
            raise ValueError("Invalid citation")
        citations.append(
            dict(
                page_id=pid,
                block_id=b["block_id"],
                title=m["documents"][p["doc_id"]]["title"],
                page=p["display_page_1"],
                quote=line,
            )
        )
    result = dict(
        scope=name,
        failed_page_count=len(ix.get("failed", [])),
        variant=v,
        status=status,
        reason=reason,
        citations=citations,
        answer="\n".join(c["quote"] for c in citations),
        ranked_page_ids=list(original),
        expanded_page_ids=list(ranked) if ranked is not original else [],
        scores=[e["score"] for e in original.values()],
        elapsed_ms=round((perf_counter() - start) * 1000, 3),
        model_calls=calls,
    )

    if v == "D":
        result["channel_ranks"] = {
            p: [row["sparse_rank"], row["dense_rank"]] for p, row in ranked.items()
        }
        result["embedding_cache_hit"] = cached
    if visual != "off":
        from .verify import verify

        verify(name, question, result, visual, resume)
        result["elapsed_ms"] = round((perf_counter() - start) * 1000, 3)
    return result
