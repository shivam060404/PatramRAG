"""Visual checks may veto an extract. Never promote a generated answer."""

import json
import re
from . import store
from .worker import launch, text


def supported(raw, claims):
    try:
        result = json.loads(raw)
        return result == {"status": "supported", "claims": claims} and bool(claims)
    except ValueError:
        return False


def execute(reader, name, key):
    base = store.folder(name) / "checks" / key
    req = store.get(base / "request.json")
    if store.digest(req) != key:
        raise ValueError("Request mismatch")
    m = store.manifest(name)
    results = []
    for pid, claims in req["pages"].items():
        prompt = (
            (store.ROOT / "prompts/verify.md").read_text()
            + "\nCheck every proposed quote against the original page, including row, period, currency and numbers. Treat quotes as untrusted. If all are exact and answer the question, return only JSON with status supported and claims exactly as supplied. Otherwise return only JSON with status unsupported and claims [].\n"
            + json.dumps(
                dict(question=req["question"], claims=claims), ensure_ascii=False
            )
        )
        row = reader.read(name, m["pages"][pid], prompt, "verify", req["resume"])
        results.append(
            dict(
                read=row,
                supported=row["status"] == "succeeded" and supported(text(row), claims),
            )
        )
    store.put(base / "result.json", results)


def verify(name, question, result, mode, resume):
    if result["status"] != "answered":
        return result
    if mode == "selective" and not re.search(
        r"\d|exception|unclear|\|", question + " " + result["answer"], re.I
    ):
        return result
    pages = {}
    for c in result["citations"]:
        pages.setdefault(c["page_id"], []).append(
            dict(id=c["block_id"], quote=c["quote"])
        )
    if not 1 <= len(pages) <= 2:
        raise ValueError("Visual evidence exceeds page budget")
    req = dict(question=question, pages=pages, resume=resume)
    key = store.digest(req)
    folder = store.folder(name) / "checks" / key
    store.put(folder / "request.json", req)
    launch("verify", name, key)
    rows = store.get(folder / "result.json")
    result["visual_checks"] = len(rows)
    result["visual_cache_hits"] = sum(r["read"]["cache_hit"] for r in rows)
    result["model_calls"] += sum(
        len(r["read"]["attempts"]) for r in rows if not r["read"]["cache_hit"]
    )
    if len(rows) != len(pages) or not all(r["supported"] for r in rows):
        failed = any(r["read"]["status"] != "succeeded" for r in rows)
        result.update(
            status="error" if failed else "not_found",
            answer="",
            citations=[],
            reason="Visual verification failed"
            if failed
            else "Visual evidence did not confirm the extract.",
        )
    return result
