"""Fast, GPU-free tests for SQL extraction, result matching and the retry loop."""
from __future__ import annotations

import sqlite3

import pytest

from sqlpilot import agent, execution
from sqlpilot import model as M


def test_extract_sql_strips_fences_and_semicolons():
    assert M.extract_sql("```sql\nSELECT  name\nFROM t;\n```") == "SELECT name FROM t"
    assert M.extract_sql("SELECT 1; SELECT 2") == "SELECT 1"


def test_same_result_order_sensitivity():
    a, b = [(1,), (2,)], [(2,), (1,)]
    assert execution.same_result(a, b, ordered=False)
    assert not execution.same_result(a, b, ordered=True)
    assert execution.same_result([(0.1 + 0.2,)], [(0.3,)], ordered=False)


@pytest.fixture
def tiny_db(tmp_path, monkeypatch):
    p = tmp_path / "shop" / "shop.sqlite"
    p.parent.mkdir()
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE item(id INTEGER PRIMARY KEY, name TEXT, price REAL)")
    con.executemany("INSERT INTO item VALUES (?,?,?)", [(1, "pen", 1.5), (2, "book", 12.0)])
    con.commit()
    con.close()
    monkeypatch.setattr(execution, "db_path", lambda db: tmp_path / db / f"{db}.sqlite")
    return "shop"


def test_exec_match(tiny_db):
    assert execution.exec_match(tiny_db, "SELECT name FROM item", "SELECT name FROM item ORDER BY id DESC")
    assert not execution.exec_match(tiny_db, "SELECT name FROM item", "SELECT nme FROM item")


def test_agent_retries_on_sql_error(tiny_db, monkeypatch):
    replies = iter(["SELECT nme FROM item", "SELECT name FROM item"])
    seen = []

    def fake_generate(tok, mdl, convs, max_new_tokens=160):
        seen.append(convs[0])
        return [next(replies)]

    monkeypatch.setattr(M, "generate", fake_generate)
    monkeypatch.setattr(agent, "build_schema", lambda db, q, r: "item(id, name, price)")
    tr = agent.solve_batch(None, None, [(tiny_db, "names?")], max_retries=2)[0]
    assert tr.sql == "SELECT name FROM item"
    assert tr.attempts == 2 and len(tr.errors) == 1
    assert "no such column" in seen[1][-1]["content"]
