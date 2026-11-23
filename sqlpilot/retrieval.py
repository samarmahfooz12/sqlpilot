"""Embedding-based schema retrieval: keep only the tables relevant to the question.

Tables are embedded once per database (bge-small); at query time the top-k tables by
cosine similarity are kept, plus any tables they reference through foreign keys.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from .data import tables

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def _encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


@lru_cache(maxsize=None)
def _index(db_id: str) -> tuple[list[str], np.ndarray]:
    t = tables(db_id)
    names = list(t)
    docs = [t[n].replace("_", " ") for n in names]
    return names, _encoder().encode(docs, normalize_embeddings=True)


def select_tables(db_id: str, question: str, k: int = 4) -> list[str]:
    names, emb = _index(db_id)
    if len(names) <= k:
        return names
    q = _encoder().encode([QUERY_PREFIX + question], normalize_embeddings=True)[0]
    top = [names[i] for i in np.argsort(-emb @ q)[:k]]
    ddl = tables(db_id)
    linked = {m for n in top for m in re.findall(r"REFERENCES (\w+)\(", ddl[n])}
    keep = set(top) | (linked & set(names))
    return [n for n in names if n in keep]  # preserve original order
