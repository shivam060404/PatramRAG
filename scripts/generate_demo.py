"""Generate deterministic, raster-only PDFs. No embedded answers."""

import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

out = Path(__file__).resolve().parents[1] / "data/synthetic"
out.mkdir(parents=True, exist_ok=True)
font = next(
    p
    for p in [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "Arial.ttf",
    ]
    if Path(p).exists()
)


def page(title, *lines, chart=False, rotate=False):
    im = Image.new("RGB", (1440, 1800), "white")
    d = ImageDraw.Draw(im)

    def label(x, y, s, size=40, color="#162944"):
        d.text((x, y), s, font=ImageFont.truetype(font, size), fill=color)

    label(100, 90, "SYNTHETIC   /   TRAINING COPY", 32, "#006858")
    label(100, 210, title, 54)
    for i, line in enumerate(lines):
        y = 380 + 110 * i
        if "|" in line:
            d.rectangle((80, y - 24, 1360, y + 75), fill="#e9f2f4")
            for j, s in enumerate(line.split("|")):
                label([100, 660, 1000][j], y, s)
        elif line == "?":
            d.rectangle((100, y, 760, y + 54), fill="#24282b")
        else:
            label(100, y, line)
    if chart:
        for i, n in enumerate([25, 40, 55]):
            x = 170 + i * 400
            d.rectangle((x, 1280 - n * 12, x + 200, 1280), fill="#007c73")
            label(x, 1190 - n * 12, str(n))
            label(x, 1320, str(2023 + i))
    return im.rotate(90, expand=True) if rotate else im


def save(name, *pages):
    fixed = time.gmtime(1700000000)
    pages[0].save(
        out / (name + ".pdf"),
        save_all=True,
        append_images=list(pages[1:]),
        resolution=180,
        quality=95,
        creationDate=fixed,
        modDate=fixed,
    )


save(
    "River Grant",
    page(
        "River Grant   /   RG-101",
        "The annual income ceiling is INR 2,50,000.",
        "Effective from 1 January 2026.",
        "The travel allowance is INR 4,000 per year.",
    ),
    page(
        "River Grant   /   Exceptions",
        "Exception for island residents only.",
        "Island residents may apply by post.",
        "All other applications require a desk visit.",
    ),
    page("River Grant   /   Activity", "Workshops held per year", chart=True),
)
save(
    "River Amendment",
    page(
        "River Grant   /   RG-102",
        "Amendment to RG-101 issued 15 June 2026.",
        "See page 2 for the revised limit.",
    ),
    page(
        "River Grant   /   Amendment",
        "RG-102 supersedes the ceiling in RG-101.",
        "Effective 1 July 2026",
        "Annual income ceiling|Previous|Revised",
        "Amount in INR|2,50,000|3,00,000",
        "The revised annual income ceiling is INR 3,00,000.",
        "The travel allowance remains unchanged.",
    ),
)
save(
    "River Skills",
    page(
        "River Skills Grant   /   RS-301",
        "The training fee is INR 12,000 per term.",
        "Only technical courses are covered.",
    ),
    page(
        "River Skills Grant   /   Appendix",
        "The workshop location is Cedar Hall.",
        rotate=True,
    ),
    page("River Skills Grant   /   Archive", "The archive reference is [unclear]", "?"),
    page(
        "River Skills Grant   /   Schedule",
        "District|April|May",
        "North|14|19",
        "South|12|20",
        "East|18|22",
        "West|16|21",
        "Values are seats per class.",
    ),
    page(
        "River Skills Grant   /   Handbook",
        "Bring the original course letter.",
        "Submit one copy at the district desk.",
        "The desk opens at noon on weekdays.",
        "Keep the receipt for the entire term.",
        "Review begins after registration closes.",
        "Course changes require a written request.",
        "A tutor must sign the request.",
        "Return unused materials to the centre.",
        "Weekend classes begin in August.",
    ),
)
