"""Gold-set evaluation: the gate numbers for factbase.

Runs every gold doc through the DEFAULT extractor (rules), into a fresh
DB, and scores precision/recall and contradiction resolution.
The same numbers are reproducible via scripts/factbase_eval.py.
"""
import json
from pathlib import Path

import pytest

from factbase.db import FactDB
from factbase.ingest import Ingester
from factbase.schema import Schema

GOLD = Path(__file__).parent / "gold"
MANIFEST = json.loads((GOLD / "manifest.json").read_text(encoding="utf-8"))


def run_gold(tmp: Path, use_llm: bool = False) -> dict:
    schema = Schema()
    db = FactDB(tmp / "gold.db")
    ing = Ingester(db, schema, use_llm=use_llm)
    for name in sorted(MANIFEST["docs"]):
        ing.apply_text((GOLD / name).read_text(encoding="utf-8"), name)
    extracted = {(r["entity_key"], r["relation"], r["value"].lower())
                 for r in db.all_facts()}

    # gold expected final state: first docs of contradiction pairs are gone,
    # second docs remain; delete-pairs expect nothing back.
    firsts = {c["first"] for c in MANIFEST["contradictions"]}
    expected = set()
    for name, triples in MANIFEST["docs"].items():
        if name in firsts:
            continue
        for e, rel, v in triples:
            expected.add((e, rel, v))

    resolved = 0
    for c in MANIFEST["contradictions"]:
        rows = db.find(c["entity"], c["relation"])
        vals = {r["value"].lower() for r in rows}
        hist = {h["value"].lower()
                for h in db.history_for(c["entity"], c["relation"])}
        if c["final"] is None:
            ok = (c["old"] not in vals and c["old"] in hist)
        else:
            ok = (vals == {c["final"]} and c["old"] in hist)
        resolved += ok
    db.close()
    tp = len(extracted & expected)
    return {
        "precision": tp / len(extracted) if extracted else 0.0,
        "recall": tp / len(expected) if expected else 0.0,
        "resolved": resolved,
        "pairs": len(MANIFEST["contradictions"]),
        "extracted": extracted,
        "expected": expected,
    }


def test_gold_metrics(tmp_path):
    m = run_gold(tmp_path)
    print()
    print(f"gold docs={len(MANIFEST['docs'])} precision={m['precision']:.3f} "
          f"recall={m['recall']:.3f} "
          f"contradictions={m['resolved']}/{m['pairs']}")
    miss = m["expected"] - m["extracted"]
    extra = m["extracted"] - m["expected"]
    if miss:
        print("missing:", sorted(miss))
    if extra:
        print("extra:", sorted(extra))
    assert m["precision"] >= 0.9
    assert m["recall"] >= 0.8
    assert m["resolved"] == m["pairs"]


def test_gold_set_big_enough():
    assert len(MANIFEST["docs"]) >= 40
    assert len(MANIFEST["contradictions"]) == 10
