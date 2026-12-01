from factbase.db import FactDB
from factbase.ingest import Ingester
from factbase.schema import Schema
from factbase.voxa_adapter import fact_context


def make_db(tmp):
    db = FactDB(tmp / "facts.db")
    Ingester(db, Schema()).apply_text(
        "Marie Curie was born in Paris.\n", "demo.txt")
    db.close()
    return tmp / "facts.db"


def test_context_found(tmp_path):
    db = make_db(tmp_path)
    ctx = fact_context("Where was Marie Curie born?", db_path=db)
    assert "Paris" in ctx and "demo.txt" in ctx


def test_context_missing_db(tmp_path):
    assert fact_context("anything?", db_path=tmp_path / "nope.db") == ""


def test_context_no_match(tmp_path):
    db = make_db(tmp_path)
    assert fact_context("who is Captain Nemo?", db_path=db) == ""
