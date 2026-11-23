"""Download Spider (questions + SQLite databases) and build schema prompts.

Questions: xlangai/spider (official HF release, CC BY-SA 4.0).
Databases: prem-research/spider re-host of the original SQLite files.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DB_DIR = DATA / "database"


@dataclass
class Example:
    db_id: str
    question: str
    query: str


def download() -> None:
    DATA.mkdir(exist_ok=True)
    for split in ("train", "validation"):
        out = DATA / f"{split}.jsonl"
        if out.exists():
            continue
        p = hf_hub_download(
            "xlangai/spider", f"spider/{split}-00000-of-00001.parquet", repo_type="dataset"
        )
        df = pd.read_parquet(p)[["db_id", "question", "query"]]
        df.to_json(out, orient="records", lines=True)
    if not DB_DIR.exists():
        snapshot_download(
            "prem-research/spider",
            repo_type="dataset",
            allow_patterns=["database/*/*.sqlite"],
            local_dir=DATA,
        )


def load(split: str) -> list[Example]:
    path = DATA / f"{'validation' if split == 'dev' else split}.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    return [Example(r["db_id"], r["question"], r["query"]) for r in rows]


def db_path(db_id: str) -> Path:
    return DB_DIR / db_id / f"{db_id}.sqlite"


@lru_cache(maxsize=None)
def tables(db_id: str) -> dict[str, str]:
    """table name -> one-line CREATE TABLE statement (types, primary and foreign keys)."""
    con = sqlite3.connect(f"file:{db_path(db_id)}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode(errors="replace")
    out: dict[str, str] = {}
    names = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    for t in names:
        cols = con.execute(f'PRAGMA table_info("{t}")').fetchall()
        fks = con.execute(f'PRAGMA foreign_key_list("{t}")').fetchall()
        parts = [f"{c[1]} {c[2] or 'text'}{' PRIMARY KEY' if c[5] == 1 and sum(x[5] > 0 for x in cols) == 1 else ''}"
                 for c in cols]
        pk = [c[1] for c in sorted(cols, key=lambda c: c[5]) if c[5]]
        if len(pk) > 1:
            parts.append(f"PRIMARY KEY ({', '.join(pk)})")
        parts += [f"FOREIGN KEY ({fk[3]}) REFERENCES {fk[2]}({fk[4] or fk[3]})" for fk in fks]
        out[t] = f"CREATE TABLE {t} ({', '.join(parts)});"
    con.close()
    return out


def schema_text(db_id: str, keep: list[str] | None = None) -> str:
    t = tables(db_id)
    names = keep if keep is not None else list(t)
    return "\n".join(t[n] for n in names if n in t)


if __name__ == "__main__":
    download()
    for s in ("train", "dev"):
        ex = load(s)
        missing = {e.db_id for e in ex if not db_path(e.db_id).exists()}
        print(s, len(ex), "examples,", len({e.db_id for e in ex}), "dbs, missing:", sorted(missing))
