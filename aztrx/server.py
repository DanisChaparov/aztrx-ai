"""Aztrx AI web service.

    uvicorn aztrx.server:app --host 0.0.0.0 --port 8000

Nothing a student sends is written to disk: photos and texts live only for the duration of the request.

Environment:
  AZTRX_RATE_PER_HOUR   solves + follow-ups per IP per hour (default 60)
  AZTRX_CONCURRENCY     model calls at once (default 2; one GPU serves a couple of streams well)
  AZTRX_TRUST_PROXY     1 = take the client IP from X-Forwarded-For (behind a reverse proxy / tunnel)
  plus the model settings in aztrx/llm.py
"""

import asyncio
import json
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .llm import LLM
from .prompts import CHECK_STUDENT_SYSTEM
from .solver import prepare_image, read_photo, stream_followup, stream_solution

WEB = Path(__file__).resolve().parent.parent / "web"
MAX_IMAGE = 10 * 1024 * 1024
MAX_TEXT = 6000


class RateLimit:
    def __init__(self, per_hour: int):
        self.per_hour = per_hour
        self.hits: dict[str, deque] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] > 3600:
            q.popleft()
        if len(q) >= self.per_hour:
            return False
        q.append(now)
        return True


class SolveIn(BaseModel):
    task: str = Field(max_length=MAX_TEXT)
    image: str | None = None  # base64 of the original photo, so figures stay visible to the model
    mode: str = "solve"       # solve | check (check the student's own solution)


class FeedbackIn(BaseModel):
    ok: bool


class AskIn(BaseModel):
    task: str = Field(max_length=MAX_TEXT)
    solution: str = Field(max_length=20000)
    question: str = Field(max_length=2000)
    history: list[dict] = Field(default_factory=list, max_length=16)


def create_app(llm: LLM | None = None) -> FastAPI:
    state = {"llm": llm}
    limit = RateLimit(int(os.getenv("AZTRX_RATE_PER_HOUR", "60")))
    gate = asyncio.Semaphore(int(os.getenv("AZTRX_CONCURRENCY", "2")))
    trust_proxy = os.getenv("AZTRX_TRUST_PROXY") == "1"
    counters = {"read": 0, "solve": 0, "ask": 0, "good": 0, "bad": 0, "started": time.time()}

    @asynccontextmanager
    async def lifespan(app):
        if state["llm"] is None:
            state["llm"] = LLM()
        yield
        await state["llm"].aclose()

    app = FastAPI(title="Aztrx AI", lifespan=lifespan, docs_url=None, redoc_url=None)

    def client_ip(req: Request) -> str:
        if trust_proxy:
            fwd = req.headers.get("cf-connecting-ip") or req.headers.get("x-forwarded-for", "")
            if fwd:
                return fwd.split(",")[0].strip()
        return req.client.host if req.client else "?"

    def check_rate(req: Request):
        if not limit.allow(client_ip(req)):
            raise HTTPException(429, "Слишком много запросов. Сделай перерыв и попробуй через несколько минут.")

    def sse(gen):
        async def body():
            async with gate:
                try:
                    async for kind, text in gen:
                        if kind == "content":
                            yield "data: " + json.dumps({"d": text}, ensure_ascii=False) + "\n\n"
                except (httpx.HTTPError, OSError):
                    yield "data: " + json.dumps({"error": "Модель сейчас недоступна, попробуй ещё раз."},
                                                ensure_ascii=False) + "\n\n"
            yield "data: {\"done\": true}\n\n"
        return StreamingResponse(body(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def decode_image(b64: str | None) -> bytes | None:
        if not b64:
            return None
        import base64
        try:
            raw = base64.b64decode(b64.split(",", 1)[-1], validate=False)
        except ValueError:
            raise HTTPException(400, "Не получилось прочитать фото.")
        if len(raw) > MAX_IMAGE:
            raise HTTPException(413, "Фото слишком большое.")
        return raw

    @app.get("/health")
    async def health():
        return {"ok": True, "model": state["llm"].config.model if state["llm"] else None,
                "served": {k: v for k, v in counters.items() if k != "started"},
                "uptime_s": int(time.time() - counters["started"])}

    @app.post("/api/read")
    async def read(req: Request, photo: UploadFile = File(...)):
        check_rate(req)
        data = await photo.read(MAX_IMAGE + 1)
        if len(data) > MAX_IMAGE:
            raise HTTPException(413, "Фото слишком большое.")
        try:
            prepare_image(data)
        except Exception:
            raise HTTPException(400, "Это не похоже на фото. Пришли JPG или PNG.")
        async with gate:
            try:
                text = await read_photo(state["llm"], data)
            except (httpx.HTTPError, OSError):
                raise HTTPException(503, "Модель сейчас недоступна, попробуй ещё раз.")
        counters["read"] += 1
        return {"text": text}

    @app.post("/api/solve")
    async def solve(req: Request, body: SolveIn):
        check_rate(req)
        if not body.task.strip() and not body.image:
            raise HTTPException(400, "Пришли фото или текст задания.")
        image = decode_image(body.image)
        counters["solve"] += 1
        system = CHECK_STUDENT_SYSTEM if body.mode == "check" else None
        return sse(stream_solution(state["llm"], body.task.strip() or "Реши задания с фото.", image, system))

    @app.post("/api/ask")
    async def ask(req: Request, body: AskIn):
        check_rate(req)
        counters["ask"] += 1
        return sse(stream_followup(state["llm"], body.task, body.solution, body.history, body.question))

    @app.post("/api/feedback")
    async def feedback(req: Request, body: FeedbackIn):
        # only a counter: no task text, no photo, no IP is kept
        check_rate(req)
        counters["good" if body.ok else "bad"] += 1
        return {"ok": True}

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    @app.get("/")
    async def index():
        return FileResponse(WEB / "index.html")

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app


app = create_app()
