#!/bin/sh
# usage: ./start.sh <model-dir> [port]
set -e
MODEL_DIR="${1:?model dir required}"
PORT="${2:-50021}"
cd "$(dirname "$0")"
exec python -m engine.main --host 127.0.0.1 --port "$PORT" --model-dir "$MODEL_DIR"
