#!/usr/bin/env bash
# Start the datagen app (macOS and Linux). Installs what it needs on the first run, then opens your browser.
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
  echo "First run: installing uv (the tool that manages Python for this app)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "Making sure everything is installed (fast after the first time)..."
uv sync --extra ml --extra gui --quiet

PORT=8501
URL="http://localhost:$PORT"
( sleep 4
  if command -v open >/dev/null 2>&1; then open "$URL"
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL" >/dev/null 2>&1
  fi ) &

echo "datagen is running at $URL  (close this window or press Ctrl+C to stop it)"
exec uv run streamlit run gui/app.py --server.port "$PORT" --server.headless true
