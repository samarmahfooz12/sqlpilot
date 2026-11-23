"""Evaluate a configuration on Spider dev and write results/<name>.json.

    python -m scripts.evaluate --name base
    python -m scripts.evaluate --name lora --adapter checkpoints/lora
    python -m scripts.evaluate --name lora_agent --adapter checkpoints/lora --retries 2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from sqlpilot import model as M
from sqlpilot.agent import solve_batch
from sqlpilot.data import load, tables
from sqlpilot.execution import SQLError, exec_match, run

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--retrieve", action="store_true")
    ap.add_argument("--retries", type=int, default=0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    dev = load("dev")[: a.limit]
    # batch similar-length prompts together for faster padded generation
    order = sorted(range(len(dev)), key=lambda i: len("".join(tables(dev[i].db_id).values())))
    tok, mdl = M.load(a.adapter)

    preds: dict[int, object] = {}
    t0 = time.perf_counter()
    for s in range(0, len(order), a.batch):
        idx = order[s: s + a.batch]
        traces = solve_batch(tok, mdl, [(dev[i].db_id, dev[i].question) for i in idx],
                             retrieve=a.retrieve, max_retries=a.retries)
        preds.update(zip(idx, traces))
        print(f"{s + len(idx)}/{len(dev)}", flush=True)
    elapsed = time.perf_counter() - t0

    rows, correct, exec_err, fixed = [], 0, 0, 0
    for i, e in enumerate(dev):
        tr = preds[i]
        ok = exec_match(e.db_id, e.query, tr.sql)
        try:
            run(e.db_id, tr.sql)
        except SQLError:
            exec_err += 1
        correct += ok
        fixed += bool(tr.errors) and ok
        rows.append({"db_id": e.db_id, "question": e.question, "gold": e.query,
                     "pred": tr.sql, "correct": ok, "attempts": tr.attempts, "errors": tr.errors})

    summary = {
        "name": a.name, "adapter": a.adapter, "retrieve": a.retrieve, "retries": a.retries,
        "n": len(dev), "execution_accuracy": round(correct / len(dev), 4),
        "invalid_sql_rate": round(exec_err / len(dev), 4),
        "fixed_by_retry": fixed,
        "seconds_per_query": round(elapsed / len(dev), 3),
        "gpu": torch.cuda.get_device_name(0),
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
