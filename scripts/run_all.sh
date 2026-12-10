#!/usr/bin/env bash
# Full experiment pipeline (sequential; one 4 GB GPU). Logs to logs/.
# Steps whose output already exists are skipped, so the script can be re-run to resume.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
mkdir -p logs
run() {
  if [ -e "$DONE" ]; then echo "== skip $NAME (exists)"; return; fi
  echo "== $(date '+%H:%M') $*"
  "$PY" -m "$@" > "logs/$NAME.log" 2>&1
  tail -14 "logs/$NAME.log" | sed -n '/^{/,/^}/p'
}

NAME=base       DONE=results/base.json       run scripts.evaluate --name base
NAME=base_agent DONE=results/base_agent.json run scripts.evaluate --name base_agent --retries 2
NAME=train      DONE=checkpoints/lora/train_meta.json run scripts.train --out checkpoints/lora --batch 1 --accum 16 --resume
NAME=lora       DONE=results/lora.json       run scripts.evaluate --name lora --adapter checkpoints/lora
NAME=lora_agent DONE=results/lora_agent.json run scripts.evaluate --name lora_agent --adapter checkpoints/lora --retries 2
NAME=lora_agent_retrieval DONE=results/lora_agent_retrieval.json \
  run scripts.evaluate --name lora_agent_retrieval --adapter checkpoints/lora --retries 2 --retrieve
echo "== done $(date '+%H:%M')"
