#!/usr/bin/env bash
# Full experiment pipeline (sequential; one 4 GB GPU). Logs to logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
mkdir -p logs
run() { echo "== $(date '+%H:%M') $*"; "$PY" -m "$@" > "logs/$NAME.log" 2>&1; tail -12 "logs/$NAME.log" | sed -n '/^{/,/^}/p'; }

NAME=base        run scripts.evaluate --name base
NAME=base_agent  run scripts.evaluate --name base_agent --retries 2
NAME=train       run scripts.train --out checkpoints/lora
NAME=lora        run scripts.evaluate --name lora --adapter checkpoints/lora
NAME=lora_agent  run scripts.evaluate --name lora_agent --adapter checkpoints/lora --retries 2
NAME=lora_agent_retrieval run scripts.evaluate --name lora_agent_retrieval --adapter checkpoints/lora --retries 2 --retrieve
echo "== done $(date '+%H:%M')"
