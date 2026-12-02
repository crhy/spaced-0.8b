from pathlib import Path

from factbase.db import FactDB
from factbase.ingest import Ingester
from factbase.schema import Schema

SCHEMA = Schema()


def fresh(tmp):
    return FactDB(tmp / "f.db")


def keys(db):
    return {(r["entity_key"], r["relation"], r["value"].lower())
            for r in db.all_facts()}


def test_single_valued_replace(tmp_path):
    db = fresh(tmp_path)
    ing = Ingester(db, SCHEMA)
    log = ing.apply_text("Ada Lovelace was born in London.", "a.txt")
    assert log == []
    log = ing.apply_text("Ada Lovelace was born in Edinburgh.", "b.txt")
    assert len(log) == 1 and log[0].kind == "replaced"
    assert log[0].old == "London" and log[0].new == "Edinburgh"
    assert keys(db) == {("ada lovelace", "born_in", "edinburgh")}
    hist = db.history_for("ada lovelace", "born_in")
    assert [h["value"] for h in hist] == ["London"]
    assert "replaced by" in hist[0]["reason"]


def test_multi_valued_accumulates(tmp_path):
    db = fresh(tmp_path)
    ing = Ingester(db, SCHEMA)
    ing.apply_text("Amina likes jazz.", "a.txt")
    ing.apply_text("Amina likes tea.", "a.txt")
    ing.apply_text("Amina likes jazz.", "b.txt")  # duplicate kept once
    assert keys(db) == {("amina", "likes", "jazz"), ("amina", "likes", "tea")}


def test_negation_deletes(tmp_path):
    db = fresh(tmp_path)
    ing = Ingester(db, SCHEMA)
    ing.apply_text("Tove likes sushi.", "a.txt")
    log = ing.apply_text("Tove quit sushi.", "b.txt")
    assert any(c.kind == "deleted" for c in log)
    assert keys(db) == set()
    hist = db.history_for("tove", "likes")
    assert hist and "negation" in hist[0]["reason"]


def test_explicit_is_not_y_deletes(tmp_path):
    db = fresh(tmp_path)
    ing = Ingester(db, SCHEMA)
    ing.apply_text("Yuki lives in Kyoto.", "a.txt")
    ing.apply_text("Yuki is not in Kyoto.", "b.txt")
    assert keys(db) == set()
    hist = db.history_for("yuki", "lives_in")
    assert hist and hist[0]["value"] == "Kyoto"


def test_low_conf_annotator_cannot_overwrite_proven_fact(tmp_path):
    db = fresh(tmp_path)
    ing = Ingester(db, SCHEMA)
    ing.apply_text("Tove is from Turku.", "a.txt")
    ing._add({"kind": "fact", "entity": "Tove", "relation": "born_in",
              "value": "Espoo", "line": 1, "conf": 0.6}, "llm")
    assert keys(db) == {("tove", "born_in", "turku")}


def test_inbox_moves_to_done(tmp_path):
    db = fresh(tmp_path)
    ing = Ingester(db, SCHEMA)
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "x.txt").write_text("Ken uses Blender.")
    (inbox / "x.md").write_text("Ken likes espresso.")
    files = Ingester.inbox_files(inbox)
    for fpath in files:
        ing.ingest_file(fpath)
        ing.move_done(fpath, tmp_path / "done")
    assert list(inbox.iterdir()) == []
    done = list((tmp_path / "done" / __import__(
        "datetime").date.today().isoformat()).iterdir())
    assert len(done) == 2
    assert len(keys(db)) == 2
