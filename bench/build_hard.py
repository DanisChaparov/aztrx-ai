"""Aztrx-Hard: harder problems to measure solving accuracy where Aztrx-Gold is too easy.

80 problems from MATH-500 in Russian (evilfreelancer/MATH-500-Russian, a translation of the MATH
benchmark test subset): levels 3-5, numeric answers only, no [asy] figures. Seeded sample, split
24 dev / 56 test. Caveat: MATH is public and old, so a model may have seen the English originals.

    python bench/build_hard.py
"""

import json
import random
import re
import urllib.request
from pathlib import Path

URL = ("https://datasets-server.huggingface.co/rows?dataset=evilfreelancer/MATH-500-Russian"
       "&config=default&split=test&offset={}&length=100")
NUM = re.compile(r"(-?)(?:(\d+(?:\.\d+)?)|\\frac\{(\d+)\}\{(\d+)\})")


def value(ans: str):
    m = NUM.fullmatch(ans.strip())
    if not m:
        return None
    sign = -1 if m.group(1) else 1
    if m.group(2):
        return sign * float(m.group(2))
    return sign * int(m.group(3)) / int(m.group(4))


def main():
    rows = []
    for off in range(0, 500, 100):
        rows += [r["row"] for r in json.load(urllib.request.urlopen(URL.format(off), timeout=60))["rows"]]
    pool = [r for r in rows if int(r["level"]) >= 3 and value(r["answer"]) is not None and "[asy]" not in r["problem"]]
    pool.sort(key=lambda r: r["unique_id"])
    sample = random.Random("aztrx-hard").sample(pool, 80)
    out = Path(__file__).parent / "data"
    for name, part in (("hard_dev", sample[:24]), ("hard_test", sample[24:])):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps({
                    "id": r["unique_id"].replace("test/", "").replace(".json", ""), "subject": r["subject"],
                    "grade": int(r["level"]), "kind": "example", "lang": "ru", "text": r["problem"],
                    "answer": [round(value(r["answer"]), 10)], "tol": 0.001, "alts": [], "forbid": []},
                    ensure_ascii=False) + "\n")
    print(f"pool={len(pool)} dev=24 test=56")


if __name__ == "__main__":
    main()
