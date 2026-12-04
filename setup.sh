#!/usr/bin/env bash
# One-time setup for rumi on a Mac (Linux works too).
# Run it from the rumi folder:   ./setup.sh
set -e
cd "$(dirname "$0")"

say() { printf "\n\033[1m%s\033[0m\n" "$1"; }

say "1/4  Checking Python (3.10 or newer)"
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10 or newer is needed. Install it with:  brew install python@3.12"
  echo "(No Homebrew? Get it from https://brew.sh first.) Then run ./setup.sh again."
  exit 1
fi
echo "Using $($PY --version)"

say "2/4  Checking Ollama"
if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama is not installed. Download it from https://ollama.com/download,"
  echo "open the app once, then run ./setup.sh again."
  exit 1
fi
if ! curl -s -o /dev/null http://localhost:11434/api/tags; then
  echo "Ollama is installed but not running. Open the Ollama app,"
  echo "then run ./setup.sh again."
  exit 1
fi
echo "Ollama is running."

say "3/4  Choosing a model"
MODELS=$(ollama list | tail -n +2 | awk '{print $1}')
if [ -n "$RUMI_MODEL" ] && echo "$MODELS" | grep -qx "$RUMI_MODEL"; then
  MODEL="$RUMI_MODEL"
elif [ -n "$MODELS" ]; then
  echo "Models you have:"
  echo "$MODELS" | sed 's/^/  /'
  MODEL=$(echo "$MODELS" | head -n 1)
  if [ -t 0 ]; then
    read -r -p "Which one should rumi use? [$MODEL] " ANSWER
    [ -n "$ANSWER" ] && MODEL="$ANSWER"
  fi
else
  MODEL="qwen2.5:7b"
  echo "You have no models yet. Downloading $MODEL (about 5 GB)..."
  ollama pull "$MODEL"
fi
echo "$MODEL" > .rumi-model
echo "rumi will think with: $MODEL  (change it any time by editing the file .rumi-model)"

say "4/4  Installing rumi"
"$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip 2>/dev/null || true
# quiet on success; if anything fails, run again with full output so the error is visible
.venv/bin/pip install -q -e '.[dev]' 2>/dev/null || .venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -q tests >/dev/null && echo "Installed, and all self-tests pass."

say "Done. Start rumi with:"
echo "  ./start.sh"
echo
echo "To start it from anywhere by just typing  rumi , run this once:"
echo "  echo \"alias rumi='$(pwd)/start.sh'\" >> ~/.zshrc && source ~/.zshrc"
