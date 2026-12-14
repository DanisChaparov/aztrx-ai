import base64
import io
import json

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from aztrx.llm import LLM, LLMConfig
from aztrx.server import create_app


def fake_ollama(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    system = body["messages"][0]["content"] if body["messages"][0]["role"] == "system" else ""
    if "переписываешь" in system:
        assert body["messages"][-1]["images"], "photo must reach the model"
        return httpx.Response(200, json={"message": {"content": "Решите уравнение $x^2 = 4$."}, "done": True})
    reply = "**Решение:** $x = \\pm 2$\n\n**Ответ:** $-2; 2$"
    if body["stream"]:
        lines = [json.dumps({"message": {"content": reply[:10]}, "done": False}),
                 json.dumps({"message": {"content": reply[10:]}, "done": True})]
        return httpx.Response(200, text="\n".join(lines))
    return httpx.Response(200, json={"message": {"content": reply}, "done": True})


def client(monkeypatch=None):
    llm = LLM(LLMConfig(), transport=httpx.MockTransport(fake_ollama))
    return TestClient(create_app(llm))


def png() -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (40, 20), "white").save(b, "PNG")
    return b.getvalue()


def sse_text(resp) -> str:
    out = ""
    for line in resp.text.split("\n\n"):
        if line.startswith("data:"):
            out += json.loads(line[5:]).get("d", "")
    return out


def test_read_photo():
    with client() as c:
        r = c.post("/api/read", files={"photo": ("p.png", png(), "image/png")})
        assert r.status_code == 200
        assert "x^2" in r.json()["text"]


def test_read_rejects_non_image():
    with client() as c:
        r = c.post("/api/read", files={"photo": ("p.txt", b"hello", "text/plain")})
        assert r.status_code == 400


def test_solve_streams_with_image():
    with client() as c:
        img = "data:image/png;base64," + base64.b64encode(png()).decode()
        r = c.post("/api/solve", json={"task": "x^2 = 4", "image": img})
        assert r.status_code == 200
        assert "**Ответ:**" in sse_text(r)
        assert '"done": true' in r.text


def test_ask_followup():
    with client() as c:
        r = c.post("/api/ask", json={"task": "x^2=4", "solution": "Ответ: 2", "question": "почему два корня?",
                                     "history": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]})
        assert r.status_code == 200 and sse_text(r)


def test_rate_limit(monkeypatch):
    monkeypatch.setenv("AZTRX_RATE_PER_HOUR", "2")
    with client() as c:
        codes = [c.post("/api/solve", json={"task": "1+1"}).status_code for _ in range(3)]
        assert codes == [200, 200, 429]


def test_index_and_health():
    with client() as c:
        assert "Aztrx" in c.get("/").text
        assert c.get("/health").json()["ok"] is True
        assert c.get("/static/manifest.webmanifest").status_code == 200


def test_feedback_counts_only():
    with client() as c:
        assert c.post("/api/feedback", json={"ok": False}).status_code == 200
        assert c.get("/health").json()["served"]["bad"] == 1
