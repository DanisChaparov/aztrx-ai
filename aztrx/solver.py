"""Reading a photo and solving a school problem.

Strategies (compared on the dev split in bench/run.py, the best one is the default):
  plain        the model with no instructions: what a student gets from a general chatbot
  aztrx        school write-up prompt, single pass
  aztrx-think  same prompt with the model's reasoning mode on
  aztrx-vote   three independent solutions, keep the one whose answer the majority agrees on
"""

import asyncio
import io
from collections import Counter
from dataclasses import dataclass

from PIL import Image, ImageOps

from .grade import answer_section, numbers
from .llm import LLM, Message
from .prompts import CHAT_SYSTEM, READ_SYSTEM, SOLVE_SYSTEM

MAX_SIDE = 1600
DEFAULT_STRATEGY = "aztrx"
# an answer longer than this is the model going in circles; at ~27 tokens/s it is already ~2 minutes
MAX_TOKENS = 3000
MAX_THINK_TOKENS = 8000


@dataclass
class Solution:
    text: str
    thinking: str = ""
    agreement: float | None = None  # share of independent solutions that reached the same answer


def prepare_image(data: bytes) -> bytes:
    """Upright, at most MAX_SIDE px, JPEG. Phone photos carry rotation in EXIF."""
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    out = io.BytesIO()
    img.save(out, "JPEG", quality=90)
    return out.getvalue()


async def read_photo(llm: LLM, image: bytes) -> str:
    msgs = [Message("system", READ_SYSTEM), Message("user", "Перепиши задания с фото.", [prepare_image(image)])]
    return (await llm.complete(msgs, think=False, temperature=0.0)).strip()


def solve_messages(task: str, strategy: str = DEFAULT_STRATEGY, image: bytes | None = None) -> list[Message]:
    images = [prepare_image(image)] if image else []
    if strategy == "plain":
        return [Message("user", task, images)]
    return [Message("system", SOLVE_SYSTEM), Message("user", task, images)]


def answer_key(text: str) -> tuple | None:
    """A comparable fingerprint of the final answer: its numbers rounded to 3 significant digits."""
    sec = answer_section(text)
    if sec is None:
        return None
    vals = [v for v, _ in numbers(sec[:300])]
    if not vals:
        return (sec.strip()[:40].lower(),)
    return tuple(sorted(float(f"{v:.3g}") for v in vals))


FINISH = ("Решение оборвалось, не дойдя до ответа. Не повторяй уже написанное: коротко доведи решение до конца "
          "и обязательно запиши итог строкой **Ответ:**.")


async def finish(llm: LLM, msgs: list[Message], draft: str) -> str:
    """A write-up cut off by the length cap gets one short pass to reach its answer."""
    if answer_section(draft) is not None:
        return draft
    tail = await llm.complete(msgs + [Message("assistant", draft), Message("user", FINISH)],
                              think=False, temperature=0.2, max_tokens=1200)
    return draft.rstrip() + "\n\n" + tail.strip()


async def solve(llm: LLM, task: str, strategy: str = DEFAULT_STRATEGY, image: bytes | None = None) -> Solution:
    msgs = solve_messages(task, strategy, image)
    if strategy == "plain":
        return Solution(await llm.complete(msgs, think=False, temperature=0.2, max_tokens=MAX_TOKENS))
    if strategy == "aztrx":
        draft = await llm.complete(msgs, think=False, temperature=0.2, max_tokens=MAX_TOKENS)
        return Solution(await finish(llm, msgs, draft))
    if strategy == "aztrx-think":
        return Solution(await llm.complete(msgs, think=True, temperature=0.2, max_tokens=MAX_THINK_TOKENS))
    if strategy == "aztrx-vote":
        drafts = [await finish(llm, msgs, await llm.complete(msgs, think=False, temperature=0.2 if i == 0 else 0.8,
                                                              max_tokens=MAX_TOKENS))
                  for i in range(3)]
        return pick_majority(drafts)
    raise ValueError(f"unknown strategy {strategy}")


def pick_majority(drafts: list[str]) -> Solution:
    keys = [answer_key(d) for d in drafts]
    counts = Counter(k for k in keys if k is not None)
    if not counts:
        return Solution(drafts[0], agreement=0.0)
    best, n = counts.most_common(1)[0]
    # ties keep the first (lowest-temperature) draft
    if n == 1:
        return Solution(drafts[0], agreement=1 / len(drafts))
    return Solution(drafts[keys.index(best)], agreement=n / len(drafts))


async def stream_solution(llm: LLM, task: str, image: bytes | None = None, system: str | None = None):
    """Streams the default single-pass solution for the web app."""
    msgs = [Message("system", system or SOLVE_SYSTEM), Message("user", task, [prepare_image(image)] if image else [])]
    async for kind, text in llm.stream(msgs, think=False, temperature=0.2, max_tokens=MAX_TOKENS):
        yield kind, text


async def stream_followup(llm: LLM, task: str, solution: str, history: list[dict], question: str):
    msgs = [Message("system", CHAT_SYSTEM), Message("user", task), Message("assistant", solution)]
    for h in history[-8:]:
        if h.get("role") in ("user", "assistant") and isinstance(h.get("content"), str):
            msgs.append(Message(h["role"], h["content"][:4000]))
    msgs.append(Message("user", question))
    async for kind, text in llm.stream(msgs, think=False, temperature=0.3, max_tokens=MAX_TOKENS):
        yield kind, text


async def _main():  # quick manual check: python -m aztrx.solver "задача"
    import sys
    llm = LLM()
    try:
        s = await solve(llm, " ".join(sys.argv[1:]) or "Решите уравнение x² − 5x + 6 = 0.")
        print(s.text)
    finally:
        await llm.aclose()


if __name__ == "__main__":
    asyncio.run(_main())
