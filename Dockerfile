FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
RUN pip install --no-cache-dir "fastapi>=0.110" "uvicorn[standard]>=0.29" "httpx>=0.27" "pillow>=10" "python-multipart>=0.0.9"
COPY aztrx ./aztrx
COPY web ./web
ENV AZTRX_OLLAMA_URL=http://ollama:11434 AZTRX_MODEL=qwen3.5:9b
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "aztrx.server:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
