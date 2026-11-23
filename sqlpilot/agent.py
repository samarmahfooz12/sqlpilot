"""Agent loop: (retrieve schema) -> generate SQL -> execute -> on error, feed the error back."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import model as M
from .data import schema_text
from .execution import SQLError, run


@dataclass
class Trace:
    sql: str
    attempts: int
    errors: list[str] = field(default_factory=list)


def build_schema(db_id: str, question: str, retrieve: bool) -> str:
    if not retrieve:
        return schema_text(db_id)
    from .retrieval import select_tables
    return schema_text(db_id, select_tables(db_id, question))


def solve_batch(tok, mdl, items: list[tuple[str, str]], *, retrieve: bool = False,
                max_retries: int = 0) -> list[Trace]:
    """items = [(db_id, question)]. Retries only queries that fail to execute."""
    convs = [M.messages(build_schema(db, q, retrieve), q) for db, q in items]
    traces = [Trace("", 0) for _ in items]
    pending = list(range(len(items)))
    for attempt in range(max_retries + 1):
        outs = M.generate(tok, mdl, [convs[i] for i in pending])
        still = []
        for i, raw in zip(pending, outs):
            sql = M.extract_sql(raw)
            traces[i].sql, traces[i].attempts = sql, attempt + 1
            if attempt == max_retries:
                continue
            try:
                run(items[i][0], sql)
            except SQLError as e:
                traces[i].errors.append(str(e))
                convs[i] = convs[i] + [
                    {"role": "assistant", "content": sql},
                    {"role": "user", "content": f"That query failed with SQLite error: {e}\n"
                                                "Return a corrected SQLite query only."}]
                still.append(i)
        pending = still
        if not pending:
            break
    return traces
