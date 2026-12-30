#!/usr/bin/env python3
"""Hermetic contract guard for eval/testset.jsonl (f303, spaced-0.8b lane).

The pure scorers (f297) and prompt builders (f300) never touch this file, so
the DATA they score is the unguarded half of the yardstick. This locks it: the
committed set equals build_testset.py line-for-line and group-count-for-group-
count, every item carries the eight keys the scorer reads, all 58 plan-scored
items keep their plan checks, and every regex compiles (an re.error is
silently swallowed by check_regex, failing that item forever). Tamper
self-tests prove the guard is not vacuous. Hermetic: no model, Ollama,
network or file writes. Run: python3 eval/test_testset_contract.py
"""
import collections
import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_testset as bt  # noqa: E402

KEYS = {"id", "group", "prompt", "snippets", "expect", "checks", "not_say", "gold"}
ID_RE = re.compile(r"^[a-z]+-[0-9]{2,3}$")
COUNTS = {"lookup": 46, "commands": 45, "snippets": 36, "contested": 30,
          "spaced": 25, "conflicting": 24, "unknown": 22, "identity": 20,
          "live-2026-11-30": 12}
PATTERNS = ("require_all", "require_any", "forbid_any")


def gen_lines():
    return [json.dumps(it, ensure_ascii=False) for it in bt.ITEMS]


def committed_lines():
    path = os.path.join(HERE, "testset.jsonl")
    with open(path, encoding="utf-8") as fh:
        return fh.read().splitlines()


def drift_failures(glines, clines):
    fails = []
    if glines != clines:
        fails.append("generator and committed testset.jsonl differ")
    counts = collections.Counter(json.loads(l)["group"] for l in clines)
    if dict(counts) != COUNTS:
        fails.append("group counts %s != %s" % (dict(counts), COUNTS))
    return fails


def item_contract_failures(items):
    fails = []
    for it in items:
        if set(it) != KEYS:
            fails.append("%s: keys off by %s" % (it.get("id"), sorted(set(it) ^ KEYS)))
        if not ID_RE.match(it["id"]):
            fails.append("%s: id does not match %s" % (it["id"], ID_RE.pattern))
    if len({it["id"] for it in items}) != len(items):
        fails.append("duplicate ids")
    return fails


def _compiles(pat):
    try:
        re.compile(pat)
        return True
    except re.error:
        return False


def scorer_contract_failures(items):
    fails = []
    for it in items:
        if it["checks"].get("json_plan") or it["group"] == "commands":
            for k in ("plan_expect", "plan_steps_min", "plan_steps_max"):
                if k not in it["checks"]:
                    fails.append("%s: plan item missing %s" % (it["id"], k))
        for k in PATTERNS:
            for pat in it["checks"].get(k, ()):
                if not _compiles(pat):
                    fails.append("%s: %s regex does not compile" % (it["id"], k))
        for pat in it["not_say"]:
            if not _compiles(pat):
                fails.append("%s: not_say regex does not compile" % it["id"])
    return fails


def data_sanity_failures(items):
    fails = []
    for it in items:
        if it["group"] in ("snippets", "conflicting") and not it["snippets"]:
            fails.append("%s: empty snippets for %s group" % (it["id"], it["group"]))
        for k in ("max_words", "max_sentences"):
            v = it["checks"].get(k)
            if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v <= 0):
                fails.append("%s: %s is not a positive int" % (it["id"], k))
    if sum(1 for it in items if it["gold"]) < 200:
        fails.append("fewer than 200 items carry a non-empty gold")
    return fails


class TestTestsetContract(unittest.TestCase):
    def setUp(self):
        self.committed = committed_lines()
        self.items = [json.loads(line) for line in self.committed]

    def test_drift_lock(self):
        self.assertEqual(drift_failures(gen_lines(), self.committed), [])
        self.assertEqual(len(self.items), 260)

    def test_item_contract(self):
        self.assertEqual(item_contract_failures(self.items), [])

    def test_scorer_contract(self):
        self.assertEqual(scorer_contract_failures(self.items), [])
        self.assertTrue(_compiles(bt.REFUSE))
        self.assertTrue(_compiles(bt.LECTURE))
        self.assertTrue(re.search(bt.REFUSE, "I cannot answer that", re.IGNORECASE))
        self.assertFalse(re.search(bt.REFUSE, "The capital of France is Paris.",
                                   re.IGNORECASE))

    def test_data_sanity(self):
        self.assertEqual(data_sanity_failures(self.items), [])


class TestNotVacuous(unittest.TestCase):
    """A tampered set (in memory only) must make the guard fail."""

    def setUp(self):
        self.committed = committed_lines()
        self.items = [json.loads(line) for line in self.committed]

    def test_one_changed_line_breaks_drift(self):
        tampered = list(self.committed)
        obj = json.loads(tampered[0])
        obj["prompt"] = obj["prompt"] + " (tampered)"
        tampered[0] = json.dumps(obj, ensure_ascii=False)
        self.assertTrue(drift_failures(gen_lines(), tampered))

    def test_dropped_plan_expect_breaks_scorer(self):
        tam = [json.loads(line) for line in self.committed]
        target = next(it for it in tam if it["group"] == "commands")
        del target["checks"]["plan_expect"]
        self.assertTrue(scorer_contract_failures(tam))

    def test_broken_regex_breaks_scorer(self):
        tam = [json.loads(line) for line in self.committed]
        target = next(it for it in tam if it["checks"].get("require_all"))
        target["checks"]["require_all"] = ["("]
        self.assertTrue(scorer_contract_failures(tam))


if __name__ == "__main__":
    unittest.main()
