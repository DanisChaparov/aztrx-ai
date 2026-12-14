"""Thin async client for the model that does the solving.

Two backends, picked by environment:
  ollama (default)  AZTRX_OLLAMA_URL=http://localhost:11434, AZTRX_MODEL=qwen3.5:9b
  openai            AZTRX_PROVIDER=openai, AZTRX_API_BASE, AZTRX_API_KEY, AZTRX_MODEL
                    (any OpenAI-compatible server: vLLM, a hosted API, ...)

Images are passed as raw bytes; each backend encodes them the way it expects.
"""

import base64
import json
import os
from dataclasses import dataclass, field
from typing import AsyncIterator

import httpx


@dataclass
class Message:
    role: str
    content: str
    images: list[bytes] = field(default_factory=list)


@dataclass
class LLMConfig:
    provider: str = "ollama"
    base_url: str = "http://localhost:11434"
    model: str = "qwen3.5:9b"
    api_key: str = ""
    timeout: float = 600.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        provider = os.getenv("AZTRX_PROVIDER", "ollama")
        if provider == "openai":
            return cls(provider, os.getenv("AZTRX_API_BASE", "https://api.openai.com/v1").rstrip("/"),
                       os.getenv("AZTRX_MODEL", "gpt-4o-mini"), os.getenv("AZTRX_API_KEY", ""))
        return cls("ollama", os.getenv("AZTRX_OLLAMA_URL", "http://localhost:11434").rstrip("/"),
                   os.getenv("AZTRX_MODEL", "qwen3.5:9b"))


class LLM:
    def __init__(self, config: LLMConfig | None = None, transport: httpx.AsyncBaseTransport | None = None):
        self.config = config or LLMConfig.from_env()
        self._client = httpx.AsyncClient(timeout=self.config.timeout, transport=transport)

    async def aclose(self):
        await self._client.aclose()

    # --- request building

    def _ollama_body(self, messages, think, temperature, stream, max_tokens):
        msgs = []
        for m in messages:
            d = {"role": m.role, "content": m.content}
            if m.images:
                d["images"] = [base64.b64encode(b).decode() for b in m.images]
            msgs.append(d)
        opts = {"temperature": temperature, "num_ctx": 8192}
        if max_tokens:
            opts["num_predict"] = max_tokens
        return {"model": self.config.model, "messages": msgs, "stream": stream, "think": think, "options": opts}

    def _openai_body(self, messages, think, temperature, stream, max_tokens):
        msgs = []
        for m in messages:
            if m.images:
                parts = [{"type": "text", "text": m.content}]
                parts += [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
                          for b in m.images]
                msgs.append({"role": m.role, "content": parts})
            else:
                msgs.append({"role": m.role, "content": m.content})
        body = {"model": self.config.model, "messages": msgs, "stream": stream, "temperature": temperature}
        if max_tokens:
            body["max_tokens"] = max_tokens
        return body

    def _headers(self):
        if self.config.provider == "openai" and self.config.api_key:
            return {"Authorization": f"Bearer {self.config.api_key}"}
        return {}

    def _url(self):
        if self.config.provider == "openai":
            return self.config.base_url + "/chat/completions"
        return self.config.base_url + "/api/chat"

    def _body(self, messages, think, temperature, stream, max_tokens):
        build = self._openai_body if self.config.provider == "openai" else self._ollama_body
        return build(messages, think, temperature, stream, max_tokens)

    # --- calls

    async def complete(self, messages: list[Message], think: bool = False, temperature: float = 0.2,
                       max_tokens: int | None = None) -> str:
        r = await self._client.post(self._url(), json=self._body(messages, think, temperature, False, max_tokens),
                                    headers=self._headers())
        r.raise_for_status()
        d = r.json()
        if self.config.provider == "openai":
            return d["choices"][0]["message"].get("content") or ""
        return d["message"].get("content") or ""

    async def stream(self, messages: list[Message], think: bool = False, temperature: float = 0.2,
                     max_tokens: int | None = None) -> AsyncIterator[tuple[str, str]]:
        """Yields (kind, text) where kind is 'thinking' or 'content'."""
        body = self._body(messages, think, temperature, True, max_tokens)
        async with self._client.stream("POST", self._url(), json=body, headers=self._headers()) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                line = line.strip()
                if not line:
                    continue
                if self.config.provider == "openai":
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    delta = json.loads(data)["choices"][0].get("delta", {})
                    if delta.get("reasoning_content"):
                        yield "thinking", delta["reasoning_content"]
                    if delta.get("content"):
                        yield "content", delta["content"]
                else:
                    d = json.loads(line)
                    msg = d.get("message", {})
                    if msg.get("thinking"):
                        yield "thinking", msg["thinking"]
                    if msg.get("content"):
                        yield "content", msg["content"]
                    if d.get("done"):
                        break
