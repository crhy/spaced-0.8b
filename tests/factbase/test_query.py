import json

from factbase.db import FactDB
from factbase.ingest import Ingester
from factbase.query import ask, export_jsonl, forget, list_facts
from factbase.schema import Schema

SCHEMA = Schema()


def make(tmp):
    db = FactDB(tmp / "f.db")
    Ingester(db, SCHEMA).apply_text(
        "Ada Lovelace was born in London.\n"
        "Ada Lovelace likes mathematics.\n"
        "Ada Lovelace likes logic.\n"
        "Grace Hopper lives in Brooklyn.\n", "a.txt")
    return db


def test_ask_exact(tmp_path):
    db = make(tmp_path)
    ans = ask(db, SCHEMA, "Where was Ada Lovelace born?")
    assert ans and [r["value"] for r in ans.rows] == ["London"]


def test_ask_synonyms_and_typo(tmp_path):
    db = make(tmp_path)
    ans = ask(db, SCHEMA, "what is Ada Lovelac's birthplace?")
    assert ans and ans.rows[0]["value"] == "London"
    ans = ask(db, SCHEMA, "What does Ada Lovelace love?")
    assert ans and {r["value"] for r in ans.rows} == {"mathematics", "logic"}


def test_ask_unknown(tmp_path):
    db = make(tmp_path)
    assert ask(db, SCHEMA, "Who is Captain Nemo?") is None


def test_list(tmp_path):
    db = make(tmp_path)
    assert len(list_facts(db)) == 4
    assert len(list_facts(db, "grace hopper")) == 1


def test_forget_id_and_entity(tmp_path):
    db = make(tmp_path)
    row = [r for r in db.all_facts()
           if r["relation"] == "lives_in"][0]
    assert forget(db, str(row["id"])) == 1
    assert len(list_facts(db)) == 3
    n = forget(db, "ada lovelace", "likes")
    assert n == 2 and len(list_facts(db)) == 1


def test_export(tmp_path):
    db = make(tmp_path)
    dest = tmp_path / "out.jsonl"
    n = export_jsonl(db, dest)
    assert n == 4
    lines = [json.loads(x) for x in
             dest.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 4
    assert {"entity_key", "relation", "value"} <= set(lines[0])
