"""Task s03: the db-query corpus generator (scripts/gen_db_train_data.py)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def _gen():
    spec = importlib.util.spec_from_file_location(
        "gtd", ROOT / "scripts" / "gen_db_train_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_display():
    g = _gen()
    assert g.display("marie curie") == "Marie Curie"
    assert g.display("spaced labs") == "Spaced Labs"


def test_span_gold():
    g = _gen()
    gold, span = g.span_gold("ada lovelace", "born_in", "Edinburgh")
    assert gold.startswith("<|db_retrieve|>ada lovelace|born_in<|/db|> ")
    assert gold.endswith(" Edinburgh.")
    assert gold[span[0]:span[1]] == "Edinburgh"


def test_make_row():
    g = _gen()
    row = g.make_row("db-query", "SYS", "Q", "G", value="V", value_span=[1, 2])
    assert row["group"] == "db-query" and row["value"] == "V"
    assert row["value_span"] == [1, 2] and row["source"] == "s03-gen"
    plain = g.make_row("db-neg", "SYS", "Q", "G")
    assert "value" not in plain and "value_span" not in plain


def _db(tmp):
    from factbase.db import FactDB
    from factbase.ingest import Ingester
    from factbase.schema import Schema
    db = FactDB(tmp / "t.db")
    Ingester(db, Schema()).apply_text(
        "Ada Lovelace was born in London.\n"
        "Dana lives in Oslo.\n"
        "Dana no longer lives in Oslo.\n", "t.txt")
    return db


def test_drops_from_db(tmp_path):
    g = _gen()
    from factbase.schema import Schema
    db = _db(tmp_path)
    schema = Schema()
    hit = {"prompt": "Where was Ada Lovelace born?", "gold": "She was born in London."}
    assert g.drops_from_db(db, schema, hit) is True
    miss = {"prompt": "Where was Ada Lovelace born?", "gold": "I don't know."}
    assert g.drops_from_db(db, schema, miss) is False
    chat = {"prompt": "Hello!", "gold": "Hi! What can I do for you?"}
    assert g.drops_from_db(db, schema, chat) is False
    db.close()


def test_build_db_resolves_conflicts_and_negations(tmp_path):
    """Gold docs through the real extractor: later contradiction files win,
    negations delete (same semantics as tests/factbase/test_gold.py)."""
    g = _gen()
    db, log = g.build_db(tmp_path / "f.db")
    facts = db.all_facts()
    assert any(r["entity_key"] == "ada lovelace" and r["relation"] == "born_in"
               and r["value"] == "Edinburgh" for r in facts)
    assert db.find("dana", "lives_in") == []          # "no longer lives in Oslo"
    assert len(log) >= 10                            # the 10 gold contradictions
    db.close()


def test_release_system_and_rule():
    import pytest
    g = _gen()
    if not g.MODFILE.exists():
        pytest.skip("work/Modelfile.lora.fromhistory not present")
    from factbase.generate import DB_RULE, with_db_rule
    sys_text = g.release_system()
    assert len(sys_text) > 1000
    full = with_db_rule(sys_text)
    assert full.startswith(sys_text + "\n") and DB_RULE in full