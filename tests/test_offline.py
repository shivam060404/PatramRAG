"""Pure fixtures and fault injection, never recorded as model results."""

import json
from types import SimpleNamespace
import sys
import numpy as np
import pytest
from circular_desk import benchmark, store, worker
from circular_desk.dense import hybrid, validate
from circular_desk.verify import supported
from circular_desk.evidence import chunks
from circular_desk.snapshots import inventory, snapshot, REV, MODEL


def test_grade_and_pool():
    rows = [
        dict(doc_id=d, corpus_id=i, page_number_in_doc=0) for i, d in enumerate("abc")
    ]
    config = dict(
        approved_documents=dict.fromkeys("abc", "fixture"),
        page_budget=2,
        seed=42,
        page_base=0,
    )
    assert benchmark.select(rows, config) == benchmark.select(rows[::-1], config)
    qrels = [
        dict(query_id=q, corpus_id=p, score=g)
        for q, p, g in [(1, 0, 1), (1, 2, 2), (2, 1, 2)]
    ]
    assert benchmark.eligibility(["1", "2", "3"], [0, 1], qrels) == {"2": {"1": 2}}
    with pytest.raises(ValueError):
        benchmark.eligibility(["1"], [0], [dict(qrels[0], score=3)])
    with pytest.raises(ValueError):
        benchmark.select(rows, dict(config, approved_documents={}))


def test_paired():
    a = dict.fromkeys(range(25), 0.5)
    b = dict.fromkeys(range(25), 0.25)
    assert benchmark.paired(a, b)["interval95_pp"] == [-25, -25]
    with pytest.raises(ValueError):
        benchmark.paired(a, {})


def test_rrf():
    blocks = [dict(page_id=p, block_id=str(i)) for i, p in enumerate("aab")]
    matrix = np.array([[1, 0], [1, 0], [0, 1]], dtype="float32")
    r = hybrid(blocks, matrix, matrix[:1], {"b": {"blocks": [blocks[-1]]}})
    assert list(r) == ["b", "a"] and r["b"]["dense_rank"] == 2
    with pytest.raises(ValueError):
        validate(matrix * 2, 3)
    with pytest.raises(ValueError):
        validate(matrix, 3, 4)


def test_reject_injections():
    claims = [dict(id="x", quote="INR 10")]
    assert supported(json.dumps(dict(status="supported", claims=claims)), claims)
    for response in [
        "{",
        "null",
        json.dumps(dict(status="supported", claims=[dict(id="z", quote="INR 10")])),
        json.dumps(dict(status="supported", claims=[dict(id="x", quote="INR 100")])),
    ]:
        assert not supported(response, claims)
    table = "<table><caption>Rates (INR)</caption><tr><th>West</th></tr><tr><td>0</td></tr></table><script>attack</script>"
    assert list(chunks(table, "C")) == ["Rates (INR) | West = 0"]
    assert "attack" not in " ".join(chunks(table, "B"))


def test_worker_environment(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "sentinel")

    def inspect(args, **kwargs):
        assert "HF_TOKEN" not in kwargs["env"]
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"

    monkeypatch.setattr(worker.subprocess, "run", inspect)
    worker.launch("pilot")


def test_cache_key_and_retry(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "ART", tmp_path)
    path = tmp_path / "pages/test"
    store.put(path, b"fixture")
    page = dict(
        page_id="fixture",
        image_path="pages/test",
        image_sha256=store.digest(b"fixture"),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(OutOfMemoryError=MemoryError, empty_cache=lambda: None)
        ),
    )

    class FaultReader(worker.Reader):
        count = 0

        def generate(self, path, prompt, budget, smaller):
            self.count += 1
            if not smaller:
                raise MemoryError()
            return "test fixture", dict(output_tokens=budget if prompt == "cut" else 2)

    r = FaultReader()
    one = r.read("test", page, "first")
    assert one["retry_count"] == 1 and not one["cache_hit"]
    assert r.read("test", page, "first")["cache_hit"] and r.count == 2
    assert not r.read("test", page, "changed")["cache_hit"]
    assert r.read("test", page, "cut")["status"] == "failed"
    assert r.count == 6


def test_changed_source(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "ART", tmp_path)
    review = tmp_path / "review"
    root = review / REV
    store.put(review / "revisions.json", {MODEL: REV})
    store.put(root / "example.py", b"")
    store.put(root / "sample.safetensors", b"fixture")
    store.put(
        review / (REV + ".approved.json"),
        dict(repo=MODEL, revision=REV, files=inventory(root)),
    )
    assert snapshot() == root
    store.put(root / "example.py", b"changed")
    with pytest.raises(ValueError):
        snapshot()


def test_public_adapter_without_reference_access(monkeypatch, tmp_path):
    from PIL import Image
    from circular_desk import evaluation, service

    monkeypatch.setattr(store, "ART", tmp_path)

    class LocalRows(list):
        def remove_columns(self, col):
            return [{k: v for k, v in r.items() if k != col} for r in self]

    calls = []

    def fixture(config, part, cols):
        calls.append(part)
        assert not set(cols) & {"answer", "raw_answers", "markdown", "bounding_boxes"}
        if part == "corpus":
            return LocalRows(
                dict(
                    doc_id=d,
                    corpus_id=i,
                    page_number_in_doc=0,
                    image=Image.new("RGB", (100, 100)),
                )
                for i, d in enumerate("ab")
            )
        if part == "queries":
            return [dict(query_id=1, language="en", query="workshop location")]
        return [dict(query_id=1, corpus_id=0, score=2)]

    monkeypatch.setattr(benchmark, "dataset", fixture)
    config = store.get(store.ROOT / "configs/evaluation.yaml")
    config.update(page_base=0, approved_documents={"a": "fixture", "b": "fixture"})
    benchmark.prepare(config)
    name = benchmark.NAME
    assert calls == ["corpus", "queries"]
    m = store.manifest(name)
    raw = b"The workshop location is Cedar Hall."
    store.put(tmp_path / "fixture.txt", raw)
    reads = {
        k: dict(
            status="failed" if k == "1" else "succeeded",
            page_id=k,
            image_hash=p["image_sha256"],
            reader_id="tesseract",
            model_revision="test-only",
            prompt_hash=None,
            decoding_config={},
            raw_hash=store.digest(raw),
            raw_output_path="fixture.txt",
        )
        for k, p in m["pages"].items()
    }
    store.put(
        store.folder(name) / "tesseract.json",
        dict(manifest_hash=m["manifest_hash"], reads=reads),
    )
    service.index(name, "A")
    evaluation.predict(name, "A", "fixture")
    assert "qrels" not in calls
    evaluation.score("fixture")
    evaluation.report("fixture")
    assert calls[-1] == "qrels"
    assert (
        store.get(evaluation.directory("fixture") / "metrics.json")["coverage"]["A"][
            "failed"
        ]
        == 1
    )


def test_query_batch_resume(tmp_path, monkeypatch):
    from circular_desk import dense

    monkeypatch.setattr(store, "ART", tmp_path)
    rev = "a" * 40
    store.put(tmp_path / "review/revisions.json", {dense.EMBEDDING: rev})
    base = store.folder("sample")
    questions = [str(i) for i in range(10)]
    store.put(dense.query_path(base, "0", rev), [1.0])
    calls = []

    def record(action, name, mode, key):
        assert (action, name, mode) == ("dense", "sample", "queries")
        pending = store.get(base / "queries" / (key + ".json"))
        calls.append(pending)
        for question in pending:
            store.put(dense.query_path(base, question, rev), [1.0])

    monkeypatch.setattr(dense, "launch", record)
    report = dense.prepare_queries("sample", questions + ["1"])
    assert report["hits"] == 1 and report["encoded"] == 9 and report["batches"] == 2
    assert dense.prepare_queries("sample", questions)["hits"] == 10
    assert calls == [questions[1:]]
    monkeypatch.setattr(dense, "INSTRUCTION", "different instruction")
    assert dense.prepare_queries("sample", questions)["hits"] == 0
