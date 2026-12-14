#!/usr/bin/env bash
# Serve Aztrx AI from this machine (GPU + Ollama) at a public https URL through a Cloudflare quick
# tunnel. No account needed; the URL changes on every start. For a permanent domain use a named
# tunnel or deploy docker-compose.yml to a GPU server.
#
#   scripts/serve_public.sh            # prints https://<random>.trycloudflare.com
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-8000}"
BIN=".tools/cloudflared"
[[ "$(uname -s)" == MINGW* || "$(uname -s)" == MSYS* ]] && BIN="$BIN.exe"
if [[ ! -x "$BIN" ]]; then
  mkdir -p .tools
  case "$(uname -s)" in
    MINGW*|MSYS*) asset=cloudflared-windows-amd64.exe ;;
    Darwin) echo "brew install cloudflared, then rerun"; exit 1 ;;
    *) asset=cloudflared-linux-amd64 ;;
  esac
  curl -fsSL -o "$BIN" "https://github.com/cloudflare/cloudflared/releases/latest/download/$asset"
  chmod +x "$BIN"
fi
AZTRX_TRUST_PROXY=1 python -m uvicorn aztrx.server:app --host 127.0.0.1 --port "$PORT" > .tools/app.log 2>&1 &
APP=$!
trap 'kill $APP 2>/dev/null' EXIT
"$BIN" tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" 2>&1 | tee .tools/tunnel.log | grep --line-buffered -o 'https://[a-z0-9-]*\.trycloudflare\.com'
