"""Score solving strategies on Aztrx-Gold.

    python bench/run.py --split dev --strategy plain aztrx aztrx-think
    python bench/run.py --split test --strategy aztrx --tag v0.1

Writes every raw solution to bench/results/raw/<split>_<strategy>[_<tag>].jsonl (resumable: problems
already present are skipped) and a summary to bench/results/<split>_<strategy>[_<tag>].json.
Test is meant to be run once per release, after the strategy was chosen on dev.
"""

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aztrx.grade import check, has_format  # noqa: E402
from aztrx.llm import LLM  # noqa: E402
from aztrx.solver import read_photo, solve  # noqa: E402

DATA = ROOT / "bench" / "data"
RES = ROOT / "bench" / "results"


def load(split):
    name = split if split.startswith("hard") else f"gold_{split}"
    with open(DATA / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def score(row, text):
    return {"correct": check(text, row["answer"], row["tol"], row["alts"], row["forbid"]),
            "format": has_format(text, row["kind"])}


def summarise(rows, results):
    by_id = {r["id"]: r for r in results}
    total = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        res = by_id[row["id"]]
        for key in ("all", row["subject"], row["kind"], "lang:" + row["lang"]):
            t = total[key]
            t[0] += 1
            t[1] += res["correct"]
            t[2] += res["format"]
    out = {k: {"n": n, "accuracy": round(c / n, 3), "format": round(f / n, 3)} for k, (n, c, f) in total.items()}
    secs = [r["seconds"] for r in results]
    out["all"]["mean_seconds"] = round(sum(secs) / len(secs), 1)
    out["all"]["solved_and_formatted"] = round(sum(r["correct"] and r["format"] for r in results) / len(results), 3)
    return out


async def run(split, strategy, tag, limit, photos=False):
    rows = load(split)[:limit] if limit else load(split)
    name = f"{split}_{strategy}" + ("_photo" if photos else "") + (f"_{tag}" if tag else "")
    raw_path = RES / "raw" / f"{name}.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["id"]] = r
    llm = LLM()
    try:
        with open(raw_path, "a", encoding="utf-8") as f:
            for i, row in enumerate(rows):
                if row["id"] in done:
                    continue
                t = time.time()
                read = None
                if photos:
                    # the app's path: photo -> transcription the student can fix -> solve with text + photo
                    image = (DATA / "photos" / f"{row['id']}.jpg").read_bytes()
                    read = await read_photo(llm, image)
                    sol = await solve(llm, read, strategy, image)
                else:
                    sol = await solve(llm, row["text"], strategy)
                rec = {"id": row["id"], "read": read, "text": sol.text, "agreement": sol.agreement,
                       "seconds": round(time.time() - t, 1), **score(row, sol.text)}
                done[row["id"]] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{name}] {i + 1}/{len(rows)} {row['id']} correct={rec['correct']} "
                      f"format={rec['format']} {rec['seconds']}s", flush=True)
    finally:
        await llm.aclose()
    # re-score from raw text so grader fixes apply to old runs too
    results = [{**done[r["id"]], **score(r, done[r["id"]]["text"])} for r in rows]
    summary = {"split": split, "strategy": strategy, "tag": tag, "photos": photos, "model": llm.config.model,
               "results": summarise(rows, results),
               "wrong": [r["id"] for r in results if not r["correct"]],
               "unformatted": [r["id"] for r in results if not r["format"]]}
    (RES / f"{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    a = summary["results"]["all"]
    print(f"== {name}: accuracy {a['accuracy']:.3f}  format {a['format']:.3f}  "
          f"both {a['solved_and_formatted']:.3f}  {a['mean_seconds']}s/problem")
    print("wrong:", summary["wrong"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "hard_dev", "hard_test"])
    ap.add_argument("--strategy", nargs="+", default=["aztrx"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--photos", action="store_true", help="solve from rendered photos (bench/make_photos.py)")
    a = ap.parse_args()
    for s in a.strategy:
        asyncio.run(run(a.split, s, a.tag, a.limit, a.photos))


if __name__ == "__main__":
    main()
