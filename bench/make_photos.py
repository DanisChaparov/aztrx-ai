"""Render Aztrx-Gold problems as phone-photo-like images to test the photo path end to end.

Textbook and handwriting fonts, paper tint, slight rotation, uneven light, blur, sensor noise and
JPEG compression. Each problem gets a fixed random look (seeded by id), so runs are comparable.
A font is only used for a problem if it has a glyph for every character in it.

    python bench/make_photos.py        -> bench/data/photos/<id>.jpg
"""

import json
import random
import textwrap
from pathlib import Path

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = Path("C:/Windows/Fonts")
PRINTED = ["arial.ttf", "times.ttf", "calibri.ttf", "georgia.ttf", "verdana.ttf", "segoeui.ttf", "tahoma.ttf"]
HANDWRITTEN = ["segoepr.ttf", "Inkfree.ttf", "comic.ttf"]
DATA = Path(__file__).parent / "data"
_cmaps = {}


def covers(font: str, text: str) -> bool:
    if font not in _cmaps:
        _cmaps[font] = set(TTFont(FONTS / font, fontNumber=0).getBestCmap())
    return all(ord(ch) in _cmaps[font] for ch in text if not ch.isspace())


def render(row: dict) -> Image.Image:
    rnd = random.Random("photo-" + row["id"])
    hand = rnd.random() < 0.35
    pool = [f for f in (HANDWRITTEN if hand else PRINTED) if covers(f, row["text"])] or \
           [f for f in PRINTED if covers(f, row["text"])] or ["arial.ttf"]
    font_name = rnd.choice(pool)
    size = rnd.randint(30, 40)
    font = ImageFont.truetype(str(FONTS / font_name), size)
    number = f"{rnd.randint(1, 900)}."
    lines = []
    for para in row["text"].split("\n"):
        lines += textwrap.wrap(para, width=rnd.randint(42, 56)) or [""]
    W = 1400
    line_h = int(size * 1.45)
    H = 140 + line_h * (len(lines) + 1)
    paper = tuple(rnd.randint(232, 250) - d for d in (0, 2, 10))
    img = Image.new("RGB", (W, H), paper)
    d = ImageDraw.Draw(img)
    if hand:  # notebook grid
        for x in range(0, W, 38):
            d.line([(x, 0), (x, H)], fill=(205, 215, 232), width=1)
        for y in range(0, H, 38):
            d.line([(0, y), (W, y)], fill=(205, 215, 232), width=1)
    ink = (rnd.randint(20, 40), rnd.randint(30, 50), rnd.randint(90, 150)) if hand else (25, 25, 30)
    y = 70
    d.text((70, y), number, font=font, fill=ink)
    x0 = 70 + int(font.getlength(number + " "))
    for i, ln in enumerate(lines):
        d.text((x0 if i == 0 else 70, y), ln, font=font, fill=ink)
        y += line_h
    # uneven light: a soft shadow from one side
    shade = Image.linear_gradient("L").rotate(rnd.choice([0, 90, 180, 270])).resize((W, H))
    k = rnd.uniform(0.15, 0.35)
    shade = shade.point(lambda v: int(v * k)).filter(ImageFilter.GaussianBlur(25))
    img = Image.composite(Image.new("RGB", (W, H), (60, 60, 60)), img, shade)
    img = img.rotate(rnd.uniform(-4, 4), expand=True, fillcolor=(90, 85, 80), resample=Image.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(rnd.uniform(0.4, 1.2)))
    noise = Image.effect_noise(img.size, rnd.uniform(8, 18)).convert("RGB")
    img = Image.blend(img, noise, 0.06)
    img.info["font"] = font_name
    return img


def main():
    out = DATA / "photos"
    out.mkdir(exist_ok=True)
    meta = {}
    for split in ("dev", "test"):
        for line in open(DATA / f"gold_{split}.jsonl", encoding="utf-8"):
            row = json.loads(line)
            img = render(row)
            img.save(out / f"{row['id']}.jpg", "JPEG", quality=random.Random(row["id"]).randint(55, 85))
            meta[row["id"]] = img.info["font"]
    print(f"{len(meta)} photos ->", out)


if __name__ == "__main__":
    main()
