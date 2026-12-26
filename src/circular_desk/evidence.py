import re
import unicodedata
from decimal import Decimal

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt


def tokens(text):
    return re.findall(
        r"[\w]+(?:[-./]\w+)*",
        re.sub(r"(?<=\d),(?=\d)", "", unicodedata.normalize("NFKC", text).casefold()),
    )


def number(s):
    s = s.strip().replace("−", "-")
    if not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{2})*,\d{3})(?:\.\d+)?", s):
        return None
    return Decimal(s.replace(",", ""))


def table_rows(table):
    grid = {}
    headers = []
    body = []
    rows = table.find_all("tr")
    if len(rows) > 1000:
        raise ValueError("Oversized table")
    for i, tr in enumerate(rows):
        col = 0
        for cell in tr.find_all(["th", "td"], recursive=False):
            while (i, col) in grid:
                col += 1
            h, w = [int(cell.get(a, 1)) for a in ("rowspan", "colspan")]
            if not (
                1 <= h <= 100
                and 1 <= w <= 100
                and col + w <= 256
                and i + h <= len(rows)
            ):
                raise ValueError("Bad span")
            for y in range(i, i + h):
                for x in range(col, col + w):
                    if (y, x) in grid:
                        raise ValueError("Overlapping cells")
                    grid[y, x] = cell.get_text(" ", strip=True)
            col += w
        (headers if tr.find("th") and not tr.find("td") else body).append(i)
    width = max((x + 1 for y, x in grid), default=0)
    paths = [
        " / ".join(dict.fromkeys(grid.get((i, j), "") for i in headers))
        for j in range(width)
    ]
    caption = table.find("caption")
    title = caption.get_text(" ", strip=True) if caption else ""
    for i in body:
        yield (title + " | " if title else "") + " | ".join(
            f"{paths[j]} = {grid.get((i, j), '[unclear]')}" for j in range(width)
        )


def windows(text, size=320, overlap=48):
    spans = list(re.finditer(r"\S+", text))
    for start in range(0, len(spans), size - overlap):
        yield text[
            spans[start].start() : spans[min(start + size, len(spans)) - 1].end()
        ]
        if start + size >= len(spans):
            break


def chunks(raw, variant):
    if variant == "A":
        yield from windows(raw)
        return
    html = MarkdownIt("commonmark", {"html": True}).enable("table").render(raw)
    soup = BeautifulSoup(html, "html.parser")
    for element in soup.find_all(["script", "style", "iframe", "object", "template"]):
        element.decompose()
    if variant == "B":
        for element in soup.find_all(["p", "tr", "li", "h1", "h2", "h3", "h4", "br"]):
            element.insert_after("\n")
        flat = "\n".join(
            " ".join(line.split())
            for line in soup.get_text(" ").splitlines()
            if line.strip()
        )
        yield from windows(flat)
        return
    heading = ""
    for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "table"]):
        if el.find_parent(["table", "li"]):
            continue
        if el.name.startswith("h"):
            heading = " ".join(el.get_text(" ", strip=True).split()[:64])
            yield heading
            continue
        parts = table_rows(el) if el.name == "table" else [el.get_text(" ", strip=True)]
        for part in parts:
            for win in windows(part, 448):
                yield (heading + "\n" + win).strip()
