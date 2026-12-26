import shutil
import subprocess
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from circular_desk import service, store
from circular_desk.evaluation import metrics
from circular_desk.evidence import chunks, number, windows


@pytest.fixture
def demo(tmp_path, monkeypatch):
    art = tmp_path / "artifacts"
    monkeypatch.setattr(store, "ART", art)
    source = tmp_path / "pdf"
    source.mkdir()
    subprocess.run(["python3", "scripts/generate_demo.py"], check=True)
    for f in Path("data/synthetic").glob("*.pdf"):
        shutil.copy(f, source)
    store.ingest("demo", source)
    store.read("demo", "tesseract", True)
    service.index("demo", "A")
    return source


def test_restart(demo):
    m = store.manifest("demo")
    assert len(m["pages"]) == 10
    store.ingest("demo", demo)
    assert store.manifest("demo") == dict(m, updated=store.manifest("demo")["updated"])
    store.read("demo", "tesseract", True)
    assert all(
        r["cache_hit"]
        for r in store.get(store.folder("demo") / "tesseract.json")["reads"].values()
    )
    for q, status in [
        ("archive reference", "unreadable"),
        ("annual income ceiling", "conflicting"),
        ("pension amount", "not_found"),
        ("What?", "ambiguous"),
        ("revised annual income ceiling", "answered"),
        ("workshop location", "answered"),
    ]:
        result = service.ask("demo", "A", q)
        assert result["status"] == status
        if status == "answered":
            c = result["citations"][0]
            assert c["page"] == 2
            assert m["pages"][c["page_id"]]["rotation"] == (
                90 if "location" in q else 0
            )
    shutil.copy(demo / "River Skills.pdf", demo / "River Amendment.pdf")
    store.ingest("demo", demo)
    with pytest.raises(ValueError, match="Stale"):
        service.ask("demo", "A", "fee")


def test_ui(demo):
    app = AppTest.from_file("src/circular_desk/ui.py", default_timeout=15).run()
    assert not app.exception and not app.error
    assert any("3,00,000" in line.value for line in app.text)
    app.text_input[0].set_value("Pension amount?").run()
    assert app.subheader[0].value == "Not found" and not app.text
    app.text_input[0].set_value("workshop location").run()
    assert "Cedar Hall" in app.text[0].value


def test_metrics():
    s = metrics([7, 7, 3, 9, 4, 5, 2], {7: 1, 2: 1})
    assert s["recall5"] == 0.5 and s["mrr10"] == s["hit5"] == 1 and not s["complete5"]
    assert metrics([], {1: 1})["recall5"] == 0
    assert metrics([], {}) is None
    assert service.fuse(["a", "a", "b"], ["b", "a"]) == ["a", "b"]


def test_table():
    raw = "<table><tr><th rowspan='2'>Area</th><th colspan='2'>INR</th></tr><tr><th>Old</th><th>New</th></tr><tr><td>West</td><td>0</td><td>2,50,000</td></tr><tr><td>East</td><td>-1</td></tr></table>"
    rows = list(chunks(raw, "C"))
    assert "INR / New = 2,50,000" in rows[0] and "[unclear]" in rows[1]
    assert number("-2,50,000") == -250000 and number("0") == 0 and number("") is None
    assert list(windows("a b c d", 3, 1)) == ["a b c", "c d"]
    assert "Amount = 0" in list(chunks("|Area|Amount|\n|---|---|\n|East|0|", "C"))[0]


def test_bounds():
    with pytest.raises(ValueError):
        store.folder("../secret")
    with pytest.raises(ValueError):
        service.inputs("demo", "../A")


def test_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ART", tmp_path / "out")
    (tmp_path / "bad.pdf").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        store.ingest("broken", tmp_path)
    with pytest.raises(ValueError):
        store.manifest("broken")


def test_amendment_and_interruption(demo, monkeypatch):
    result = service.ask("demo", "A", "What changed on 1 July 2026?")
    assert [c["page"] for c in result["citations"]] == [1, 2]
    assert (
        service.ask("demo", "A", "What changed on 1 July 2031?")["status"]
        == "not_found"
    )
    real = store.put

    def interrupt(path, data):
        real(path, data)
        if path.name == "manifest.json" and data["state"] == "running":
            raise KeyboardInterrupt()

    with monkeypatch.context() as patch:
        patch.setattr(store, "put", interrupt)
        with pytest.raises(KeyboardInterrupt):
            store.ingest("demo", demo)
    with pytest.raises(ValueError):
        store.manifest("demo")
    store.ingest("demo", demo)
    assert len(store.manifest("demo")["pages"]) == 10
    m = store.manifest("demo")
    store.image(m["pages"][result["citations"][1]["page_id"]]).unlink()
    with pytest.raises(FileNotFoundError):
        service.ask("demo", "A", "revised annual income ceiling")


def test_no_reader_substitution(monkeypatch):
    monkeypatch.setattr(
        "circular_desk.doctor.inspect_host",
        lambda profile: {"errors": ["GPU unavailable"]},
    )
    with pytest.raises(ValueError, match="Patram blocked"):
        store.read("demo", "patram", True)
