import hashlib
import json
import os
import re
import subprocess
import time
from contextlib import closing
from datetime import datetime, timezone
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

import pypdfium2 as pdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"


def digest(data):
    return hashlib.sha256(
        data if isinstance(data, bytes) else json.dumps(data, sort_keys=True).encode()
    ).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def folder(name):
    if not re.fullmatch("[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid collection or run")
    return ART / "collections" / name


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp" + str(os.getpid()))
    tmp.write_bytes(
        data
        if isinstance(data, bytes)
        else json.dumps(data, indent=2, ensure_ascii=False).encode()
    )
    tmp.replace(path)


def get(path):
    return json.loads(path.read_bytes())


def image(page):
    path = (ART / page["image_path"]).resolve()
    if (
        not path.is_relative_to((ART / "pages").resolve())
        or digest(path.read_bytes()) != page["image_sha256"]
    ):
        raise ValueError("Missing or changed page")
    return path


def ingest(collection, source, dpi=180, cap=500, pixels=16000000):
    files = sorted(source.glob("*.pdf"))
    if not files or dpi <= 0:
        raise ValueError("Supply approved PDFs and positive DPI")
    base = folder(collection)
    settings = dict(
        dpi=dpi,
        renderer=version("pypdfium2"),
        pixels=pixels,
        orientation="landscape-clockwise-demo-v1" if collection == "demo" else "native",
    )
    pages = {}
    docs = {}
    failures = []

    def checkpoint(state):
        body = dict(
            schema=1,
            collection_id=collection,
            documents=docs,
            pages=pages,
            settings=settings,
            failures=failures,
            state=state,
        )
        put(
            base / "manifest.json",
            dict(body, manifest_hash=digest(body), updated=now()),
        )

    checkpoint("running")
    for path in files:
        raw = path.read_bytes()
        doc = digest(raw)
        if doc in docs:
            continue
        docs[doc] = dict(
            doc_id=doc,
            title=path.stem,
            source_uri=path.name,
            content_sha256=doc,
            rights_note="synthetic" if collection == "demo" else "local",
            edition=path.stem,
            issued_on=None,
            effective_from=None,
            supersedes=None,
        )
        try:
            with pdf.PdfDocument(raw) as document:
                if len(document) + len(pages) > cap:
                    raise ValueError("Page cap exceeded")
                for i in range(len(document)):
                    pid = f"{doc}-{i}"
                    row = pages[pid] = dict(
                        page_id=pid,
                        doc_id=doc,
                        pdf_index_0=i,
                        display_page_1=i + 1,
                        printed_label=None,
                        benchmark_corpus_id=None,
                        status="running",
                    )
                    cache = ART / "pages" / digest([pid, settings])
                    try:
                        if (cache / "page.json").exists():
                            saved = get(cache / "page.json")
                            image(saved)
                            row.update(saved)
                            continue
                        with closing(document[i]) as p:
                            if (p.get_width() * dpi / 72 + 1) * (
                                p.get_height() * dpi / 72 + 1
                            ) > pixels:
                                raise ValueError("Pixel cap exceeded")
                            im = p.render(scale=dpi / 72).to_pil().convert("RGB")
                            rotation = p.get_rotation()
                        if collection == "demo" and im.width > im.height:
                            im = im.transpose(Image.Transpose.ROTATE_270)
                            rotation = (rotation + 90) % 360
                        if im.convert("L").getextrema()[0] > 248:
                            raise ValueError("Blank page")
                        buf = BytesIO()
                        im.save(buf, "PNG")
                        data = buf.getvalue()
                        dest = cache / "page.png"
                        put(dest, data)
                        row.update(
                            image_path=str(dest.relative_to(ART)),
                            image_sha256=digest(data),
                            width=im.width,
                            height=im.height,
                            rotation=rotation,
                            status="succeeded",
                        )
                        put(cache / "page.json", row)
                    except Exception as exc:
                        row.update(status="failed", error=str(exc))
                        failures.append([pid, str(exc)])
                    checkpoint("running")
        except Exception as exc:
            failures.append([path.name, str(exc)])
    checkpoint("finished")
    print(len(pages), "pages", failures)
    if failures:
        raise ValueError("Incomplete rendering. Inspect manifest.")


def manifest(name):
    m = get(folder(name) / "manifest.json")
    if (
        m["state"] != "finished"
        or m["collection_id"] != name
        or m["failures"]
        or not m["pages"]
        or m["manifest_hash"]
        != digest({k: v for k, v in m.items() if k not in ("updated", "manifest_hash")})
    ):
        raise ValueError("Incomplete or invalid manifest. Re-ingest.")
    return m


def read(name, reader, resume):
    if reader == "patram":
        from .worker import launch
        from .doctor import inspect_host

        folder(name)
        if inspect_host("gpu")["errors"]:
            raise ValueError("Patram blocked. Run desk doctor --profile gpu")
        return launch("read", name, str(int(resume)), timeout=86400)
    if reader != "tesseract":
        raise ValueError("Patram blocked. Run desk doctor --profile gpu")
    m = manifest(name)
    rev = subprocess.check_output(["tesseract", "--version"], text=True).splitlines()[0]
    lang = (
        Path(
            subprocess.check_output(["tesseract", "--list-langs"], text=True).split(
                '"'
            )[1]
        )
        / "eng.traineddata"
    )
    cfg = dict(lang="eng", psm=6, pack=digest(lang.read_bytes()))
    reads = {}
    hits = 0
    dest = folder(name) / (reader + ".json")

    def save():
        put(dest, dict(manifest_hash=m["manifest_hash"], reads=reads))

    save()
    for pid, p in m["pages"].items():
        path = image(p)
        key = digest([reader, rev, cfg, p["image_sha256"], "page"])
        directory = ART / "reads" / name / key
        meta = directory / "read.json"
        raw = directory / "raw.txt"
        if resume and meta.exists() and raw.exists():
            old = get(meta)
            if (
                old["status"] == "succeeded"
                and digest(raw.read_bytes()) == old["raw_hash"]
            ):
                reads[pid] = dict(old, page_id=pid, cache_hit=True)
                hits += 1
                save()
                continue
        r = reads[pid] = dict(
            schema=1,
            page_id=pid,
            reader_id=reader,
            model_revision=rev,
            image_hash=p["image_sha256"],
            prompt_hash=None,
            decoding_config=cfg,
            raw_output_path=str(raw.relative_to(ART)),
            retry_count=0,
            cache_hit=False,
            created=now(),
        )
        start = time.perf_counter()
        try:
            out = subprocess.run(
                ["tesseract", str(path), "stdout", "-l", "eng", "--psm", "6"],
                capture_output=True,
                timeout=90,
                check=True,
            ).stdout
            put(raw, out)
            if not out.strip():
                raise ValueError("Empty OCR")
            r.update(status="succeeded", raw_hash=digest(out))
        except Exception as exc:
            r.update(status="failed", error=str(exc))
        r["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 2)
        put(meta, r)
        save()
    print(len(reads), "reads,", hits, "cache hits")
    if any(r["status"] != "succeeded" for r in reads.values()):
        if name == "vidore-energy":
            print("Partial OCR coverage. Failed pages remain in scoring.")
        else:
            raise ValueError("OCR failed. Inspect " + str(dest))
