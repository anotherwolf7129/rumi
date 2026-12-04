#!/usr/bin/env bash
# Start rumi. Works from any folder, and always keeps rumi's memory in the rumi folder.
cd "$(dirname "$0")"
if [ ! -x .venv/bin/rumi ]; then
  echo "rumi is not set up yet. Run ./setup.sh first."
  exit 1
fi
MODEL="${RUMI_MODEL:-$(cat .rumi-model 2>/dev/null)}"
if [ -n "$MODEL" ]; then
  exec .venv/bin/rumi --model "$MODEL" "$@"
else
  exec .venv/bin/rumi "$@"
fi
