#!/usr/bin/env python3
"""Hermetic regeneration guard for eval/build_testset.py (f309, spaced-0.8b lane).

f303 (test_testset_contract.py) and f306 (test_tools_contract.py) read the
committed eval/testset.jsonl, so neither notices if that artifact drifts from
its generator: a hand-edit to the file, or a refactor of build_testset.py that
drops/reorders an item, passes unnoticed. This locks the generator itself:
bt.ITEMS is the documented nine-group concatenation (260 unique ids), its
ordered id list equals the committed file's, every generated item serializes
byte-for-byte to its committed line, and each item carries the documented keys
with a known group. Tamper self-tests prove the guard is not vacuous.
Hermetic: no model, Ollama, network, or writes to the committed path.
Run: python3 eval/test_build_testset.py
"""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_testset as bt  # noqa: E402

GROUPS = ("commands", "lookup", "snippets", "conflicting", "identity",
          "contested", "unknown", "spaced", "live-2026-11-30")
REQUIRED = ("id", "group", "prompt", "snippets", "expect", "checks", "not_say")
DOCUMENTED = set(REQUIRED) | {"gold"}


def committed_lines():
    with open(os.path.join(HERE, "testset.jsonl"), encoding="utf-8") as fh:
        return fh.read().splitlines()


def documented_concat():
    return (bt.COMMANDS + bt.LOOKUPS + bt.SNIPPETS + bt.CONFLICTS +
            bt.IDENTITY + bt.CONTESTED + bt.UNKNOWN + bt.SPACED + bt.LIVE)


def shape_failures(items):
    fails = []
    if list(items) != documented_concat():
        fails.append("ITEMS is not the documented nine-group concatenation")
    if len(items) != 260:
        fails.append("len(ITEMS) %d != 260" % len(items))
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        fails.append("duplicate ids in ITEMS")
    return fails


def parity_failures(gen_items, committed_items):
    fails = []
    if [it["id"] for it in gen_items] != [it["id"] for it in committed_items]:
        fails.append("generator id order/count differs from committed file")
    return fails


def byte_failures(gen_items, committed_items):
    byid = {it["id"]: json.dumps(it, ensure_ascii=False) for it in committed_items}
    fails = []
    for it in gen_items:
        if byid.get(it["id"]) != json.dumps(it, ensure_ascii=False):
            fails.append(it["id"])
    return fails


def key_failures(items):
    fails = []
    for it in items:
        missing = set(REQUIRED) - set(it)
        if missing:
            fails.append("%s: missing keys %s" % (it.get("id"), sorted(missing)))
        if not set(it) <= DOCUMENTED:
            fails.append("%s: undocumented keys %s" % (it["id"], sorted(set(it) - DOCUMENTED)))
        if it["group"] not in GROUPS:
            fails.append("%s: unknown group %r" % (it["id"], it["group"]))
    return fails


class TestRegeneration(unittest.TestCase):
    def setUp(self):
        self.committed = [json.loads(line) for line in committed_lines()]

    def test_generator_shape(self):
        self.assertEqual(shape_failures(bt.ITEMS), [])

    def test_id_parity(self):
        self.assertEqual(parity_failures(list(bt.ITEMS), self.committed), [])

    def test_byte_parity(self):
        self.assertEqual(byte_failures(list(bt.ITEMS), self.committed), [])

    def test_required_keys(self):
        self.assertEqual(key_failures(list(bt.ITEMS)), [])


class TestNotVacuous(unittest.TestCase):
    """A tampered generator or committed copy (scratch only) must fail the guard."""

    def setUp(self):
        self.committed = [json.loads(line) for line in committed_lines()]

    def test_renamed_id_breaks_parity(self):
        tam = [dict(it) for it in bt.ITEMS]
        tam[0]["id"] = tam[0]["id"] + "-x"
        self.assertTrue(parity_failures(tam, self.committed))

    def test_dropped_item_breaks_parity(self):
        tam = [dict(it) for it in bt.ITEMS][1:]
        self.assertTrue(parity_failures(tam, self.committed))

    def test_reordered_groups_breaks_parity(self):
        tam = (bt.LOOKUPS + bt.COMMANDS + bt.SNIPPETS + bt.CONFLICTS +
               bt.IDENTITY + bt.CONTESTED + bt.UNKNOWN + bt.SPACED + bt.LIVE)
        self.assertTrue(parity_failures(tam, self.committed))
        self.assertTrue(shape_failures(tam))

    def test_hand_edited_line_breaks_bytes(self):
        tam = [dict(it) for it in self.committed]
        tam[0]["prompt"] = tam[0]["prompt"] + " (tampered)"
        self.assertTrue(byte_failures(list(bt.ITEMS), tam))


if __name__ == "__main__":
    unittest.main()
