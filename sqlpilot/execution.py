"""Run SQL against Spider SQLite DBs and score execution accuracy.

Execution match = predicted and gold queries return the same rows
(as multisets; order-sensitive only when the gold query has ORDER BY).
"""
from __future__ import annotations

import sqlite3
import threading
from collections import Counter

from .data import db_path

TIMEOUT_S = 10.0


class SQLError(Exception):
    pass


def run(db_id: str, sql: str, timeout: float = TIMEOUT_S) -> list[tuple]:
    con = sqlite3.connect(f"file:{db_path(db_id)}?mode=ro", uri=True, check_same_thread=False)
    con.text_factory = lambda b: b.decode(errors="replace")
    timer = threading.Timer(timeout, con.interrupt)
    timer.start()
    try:
        return con.execute(sql).fetchall()
    except Exception as e:  # sqlite3.Error, interrupted, etc.
        raise SQLError(str(e)) from e
    finally:
        timer.cancel()
        con.close()


def _norm(v):
    if isinstance(v, float):
        return round(v, 6)
    return v


def same_result(gold: list[tuple], pred: list[tuple], ordered: bool) -> bool:
    g = [tuple(map(_norm, r)) for r in gold]
    p = [tuple(map(_norm, r)) for r in pred]
    if ordered:
        return g == p
    return Counter(g) == Counter(p)


def exec_match(db_id: str, gold_sql: str, pred_sql: str) -> bool:
    try:
        pred = run(db_id, pred_sql)
    except SQLError:
        return False
    gold = run(db_id, gold_sql)
    return same_result(gold, pred, ordered="order by" in gold_sql.lower())
