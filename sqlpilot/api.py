"""FastAPI service.   uvicorn sqlpilot.api:app --port 8000

Env: SQLPILOT_ADAPTER (default checkpoints/lora), SQLPILOT_RETRIES (default 2).
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .agent import solve_batch
from .data import db_path
from .execution import SQLError, run

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    from . import model as M
    adapter = os.environ.get("SQLPILOT_ADAPTER", "checkpoints/lora")
    STATE["tok"], STATE["model"] = M.load(adapter if os.path.isdir(adapter) else None)
    yield
    STATE.clear()


app = FastAPI(title="SQLPilot", lifespan=lifespan)


class Query(BaseModel):
    db_id: str
    question: str
    execute: bool = True


@app.get("/health")
def health():
    return {"ok": "model" in STATE}


@app.post("/query")
def query(q: Query):
    if not db_path(q.db_id).exists():
        raise HTTPException(404, f"unknown database {q.db_id}")
    t0 = time.perf_counter()
    tr = solve_batch(STATE["tok"], STATE["model"], [(q.db_id, q.question)],
                     max_retries=int(os.environ.get("SQLPILOT_RETRIES", "2")))[0]
    resp = {"sql": tr.sql, "attempts": tr.attempts, "errors": tr.errors}
    if q.execute:
        try:
            resp["rows"] = run(q.db_id, tr.sql)[:100]
        except SQLError as e:
            resp["execution_error"] = str(e)
    resp["latency_ms"] = round((time.perf_counter() - t0) * 1000)
    return resp
