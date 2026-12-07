"""Task s03: the db-query runtime protocol (factbase.generate + voxa adapter)."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

from factbase import generate as g
from factbase.db import FactDB
from factbase.ingest import Ingester
from factbase.schema import Schema

SCHEMA = Schema()


def _tl():
    spec = importlib.util.spec_from_file_location("tl", ROOT / "scripts" / "train_lora.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make(tmp):
    db = FactDB(tmp / "f.db")
    Ingester(db, SCHEMA).apply_text(
        "Ada Lovelace was born in London.\n"
        "Ada Lovelace likes mathematics.\n", "a.txt")
    return db


def test_db_tokens_match_train_lora():
    assert g.DB_TOKENS == _tl().DB_TOKENS


def test_strip_span():
    assert g.strip_span("<|db_retrieve|>ada lovelace|born_in<|/db|> London.") == " London."
    assert g.strip_span("no span here") == "no span here"


def test_span_re():
    m = g.SPAN_RE.search("x <|db_retrieve|>ada lovelace|born_in<|/db|> y")
    assert m and m.group(1) == "ada lovelace" and m.group(2) == "born_in"
    assert g.SPAN_RE.search("incomplete <|db_retrieve|>ada") is None


def test_with_db_rule():
    s = g.with_db_rule("SYS")
    assert s.startswith("SYS\n") and g.DB_RULE in s


def test_lookup_exact_synonym_fuzzy(tmp_path):
    db = make(tmp_path)
    assert [r["value"] for r in g.lookup("ada lovelace", "born_in", db, SCHEMA)] == ["London"]
    # synonym relation + fuzzy entity
    assert [r["value"] for r in g.lookup("ada lovelac", "birthplace", db, SCHEMA)] == ["London"]


def test_lookup_unknown_entity_and_relation(tmp_path):
    db = make(tmp_path)
    assert g.lookup("captain nemo", "born_in", db, SCHEMA) == []
    assert g.lookup("ada lovelace", "favorite_color", db, SCHEMA) == []


def test_lookup_respects_span_relation_after_delete(tmp_path):
    """Unlearning contract: delete the row -> the relation is unknown even though
    the entity still has other facts."""
    db = make(tmp_path)
    row = [r for r in db.all_facts() if r["relation"] == "born_in"][0]
    db.delete(row["id"], "test")
    assert g.lookup("ada lovelace", "born_in", db, SCHEMA) == []
    assert [r["value"] for r in g.lookup("ada lovelace", "likes", db, SCHEMA)] == ["mathematics"]
    db.close()


def test_unknown_reply():
    assert g.UNKNOWN_REPLY == "I don't have that stored."


def test_db_answer_delegates_to_generate(monkeypatch):
    import factbase.voxa_adapter as va
    calls = {}

    def fake_generate(question, db_path, model, base_url, system=None, **kw):
        calls.update(q=question, db=str(db_path), model=model, base_url=base_url,
                     system=system, kw=kw)
        return ("ok", None)

    monkeypatch.setattr(va, "generate", fake_generate)
    out = va.db_answer("hi", db_path="/x/f.db", model="m", system="S")
    assert out == ("ok", None)
    assert calls["q"] == "hi" and calls["model"] == "m" and calls["system"] == "S"