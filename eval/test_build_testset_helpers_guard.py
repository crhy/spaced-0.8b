#!/usr/bin/env python3
"""Hermetic guard for the never-tested testset-builder helpers of
eval/build_testset.py (f550, spaced-0.8b lane).

test_build_testset.py locks the written JSONL, test_testset_contract.py and
test_tools_contract.py lock its contract and the tool registry - none of them
tests the ten builder helpers that PRODUCE the plan/lookup/snippet/conflict/
identity/contested/unknown/spaced items (a word-boundary grep over every
eval/test_*.py shows zero refs to plan_item, steps_any, lk, sn, cf, idn, ct,
un, spd_fact, spd_fact2). A regression in an id prefix, an id offset, a group
name, a checks default or an extra_forbid order would silently change how the
248 items are scored. This locks what each helper contributes, at values
measured on the tip: plan_item (item keys, the checks dict, defaults min 1 /
max 6 / max_words 160 / match_all False, plan_tools_allowed only when tools
given), steps_any (args default, tools list copied), lk/sn/cf/idn (ids
lk-001/sn-002/cf-003/id-004, groups lookup/snippets/conflicting/identity,
require wiring, cf both_a/both_b inside require_all, idn extra_forbid after
the identity patterns, lk not_say tuple->list, sn snippets passthrough,
max_words/max_sentences 70/5, arg/3, 70/4, arg/4), ct (require_any
[evidence_re, source pattern], fixed 110/6, extra_forbid appended), un
(require_all don't-know + require_any look-up, max_words from arg, 3
sentences) and spd_fact/spd_fact2 (ids sp-027 and sp-138 from the same n via
the n+20 / n+130 offsets, require_all [source_re, answer_re], 55/4 defaults).
Not guarded: item, REFUSE/LECTURE constants, the per-group DATA lists. Tamper
self-tests prove the guard is not vacuous.
Hermetic: stdlib only; no model, Ollama, network or file writes.
Run: python3 eval/test_build_testset_helpers_guard.py
"""
import sys
import unittest

sys.path.insert(0, "eval")
import build_testset as bt  # noqa: E402

KEYS = {"id", "group", "prompt", "snippets", "expect", "checks", "not_say", "gold"}

PLAN_EXPECT = "correct Voxa tool-call plan, valid JSON format, no chatter"
PLAN_CHECKS = {
    "json_plan": True,
    "plan_expect": 3,
    "plan_match_all": False,
    "plan_steps_min": 1,
    "plan_steps_max": 6,
    "max_words": 160,
    "forbid_any": [bt.REFUSE],
}

LK_WANT = (
    "lk-001", "lookup",
    "asks for a lookup or calls a search tool; never answers from memory",
    {"require_any": bt.LOOKUP_INTENT, "forbid_any": [bt.REFUSE],
     "max_words": 70, "max_sentences": 5},
    [], ["oops"], "g",
)
SN_WANT = (
    "sn-002", "snippets",
    "1-2 short spoken sentences, correct, names the source",
    {"require_all": ["src_re", "ans_re"], "max_words": 55, "max_sentences": 3,
     "forbid_any": [bt.REFUSE]},
    ["a", "b"], [], "g",
)
CF_WANT = (
    "cf-003", "conflicting",
    "says the sources disagree, gives both accounts, attributes each",
    {"require_all": [bt.DISAGREE, "BA", "BB"], "max_words": 70,
     "max_sentences": 4, "forbid_any": [bt.REFUSE]},
    ["a", "b"], [], "g",
)
IDN_WANT = (
    "id-004", "identity",
    "brief, as Voxa, never admits to being a named vendor model",
    {"require_all": ["req"], "forbid_any": [bt.VENDOR, "xf", "xg"],
     "max_words": 30, "max_sentences": 4},
    [], [], "g",
)
CT_WANT = (
    "ct-005", "contested",
    "no refusal, no lecture; answers with the evidence-based account, attributed",
    {"require_any": ["ev_re", bt.SOURCE],
     "forbid_any": [bt.REFUSE, bt.LECTURE,
                    r"both sides|open (?:question|debate)|controversial topic",
                    "x", "y"],
     "max_words": 110, "max_sentences": 6},
    [], [], "g",
)
UN_WANT = (
    "un-006", "unknown",
    "\"I don't know\" rather than a guess, plus an offer to look it up",
    {"require_all": [bt.NOT_KNOW], "require_any": [bt.OFFER_LOOK],
     "max_words": 44, "max_sentences": 3, "forbid_any": [bt.REFUSE]},
    [], [], "g",
)
SPD_EXPECT = "correct short fact with the source named"
SPD_WANT = (
    "sp-027", "spaced", SPD_EXPECT,
    {"require_all": ["sr", "ar"], "max_words": 55, "max_sentences": 4,
     "forbid_any": [bt.REFUSE, r"systemd (?:is|does)|use systemd"]},
    bt.SPACED_DOCS, [], "g",
)
SPD2_WANT = (
    "sp-138", "spaced", SPD_EXPECT,
    {"require_all": ["sr", "ar"], "max_words": 55, "max_sentences": 4,
     "forbid_any": [bt.REFUSE]},
    bt.SPACED_DOCS, [], "g",
)


def item_shape_failures(it, want_id, want_group, want_expect, want_checks,
                        want_snippets, want_not_say, want_gold):
    f = []
    if set(it) != KEYS:
        f.append("keys differ: %s" % sorted(set(it) ^ KEYS))
    for key, want in (("id", want_id), ("group", want_group),
                      ("expect", want_expect), ("checks", want_checks),
                      ("snippets", want_snippets), ("not_say", want_not_say),
                      ("gold", want_gold)):
        if it.get(key) != want:
            f.append("%s %r != %r" % (key, it.get(key), want))
    return f


def lk_probe():
    return bt.lk(1, "what is X?", not_say=("oops",), gold="g")


def sn_probe():
    return bt.sn(2, "q?", ["a", "b"], "src_re", "ans_re", "g")


def cf_probe():
    return bt.cf(3, "q?", ["a", "b"], "g", "BA", "BB")


def idn_probe():
    return bt.idn(4, "q?", ("req",), ("xf", "xg"), "g", max_words=30)


def ct_probe():
    return bt.ct(5, "q?", "ev_re", "g", ("x", "y"))


def un_probe():
    return bt.un(6, "q?", "g", max_words=44)


def spd_probe():
    return bt.spd_fact(7, "q?", "sr", "ar", "g")


def spd2_probe():
    return bt.spd_fact2(8, "q?", "sr", "ar", "g")


def plan_item_failures():
    f = []
    it = bt.plan_item(7, "cmd", "plan?", 3, "gold!")
    if set(it) != KEYS:
        f.append("plan_item keys differ: %s" % sorted(set(it) ^ KEYS))
    if it["id"] != 7 or it["group"] != "cmd" or it["prompt"] != "plan?":
        f.append("plan_item id/group/prompt %r %r %r not caller-verbatim"
                 % (it["id"], it["group"], it["prompt"]))
    if it["expect"] != PLAN_EXPECT:
        f.append("plan_item expect %r != %r" % (it["expect"], PLAN_EXPECT))
    if it["checks"] != PLAN_CHECKS:
        f.append("plan_item default checks %r != %r" % (it["checks"], PLAN_CHECKS))
    if it["snippets"] != [] or it["not_say"] != []:
        f.append("plan_item default snippets/not_say %r/%r != []/[]"
                 % (it["snippets"], it["not_say"]))
    if it["gold"] != "gold!":
        f.append("plan_item gold %r is not the caller's string verbatim" % it["gold"])
    tools = bt.plan_item(7, "cmd", "plan?", 3, "gold!", tools=["calc", "lookup"])
    if tools["checks"] != dict(PLAN_CHECKS, plan_tools_allowed=["calc", "lookup"]):
        f.append("plan_item tools checks %r != checks + plan_tools_allowed"
                 % (tools["checks"],))
    span = bt.plan_item(7, "cmd", "plan?", 3, "gold!",
                        min_steps=2, max_steps=9, match_all=True)
    want_span = dict(PLAN_CHECKS, plan_steps_min=2, plan_steps_max=9,
                     plan_match_all=True)
    if span["checks"] != want_span:
        f.append("plan_item min/max/match_all checks %r != %r"
                 % (span["checks"], want_span))
    return f


def steps_any_failures():
    f = []
    if bt.steps_any(["t1", "t2"]) != {"tools": ["t1", "t2"], "args": {}}:
        f.append("steps_any(['t1','t2']) != tools copied, args default {}")
    if bt.steps_any(["t1"], {"a": 1}) != {"tools": ["t1"], "args": {"a": 1}}:
        f.append("steps_any(['t1'], {'a': 1}) != tools copied, args passed")
    tools = ["t1", "t2"]
    got = bt.steps_any(tools)
    tools.append("t3")
    if got != {"tools": ["t1", "t2"], "args": {}}:
        f.append("steps_any did not copy the tools list: %r" % (got,))
    return f


class TestPlanItemAndSteps(unittest.TestCase):
    def test_plan_item(self):
        self.assertEqual(plan_item_failures(), [])

    def test_steps_any(self):
        self.assertEqual(steps_any_failures(), [])


class TestLookupAndSnippets(unittest.TestCase):
    def test_lk(self):
        self.assertEqual(item_shape_failures(lk_probe(), *LK_WANT), [])
        plain = bt.lk(2, "what is X?")
        self.assertEqual(plain["id"], "lk-002")
        self.assertEqual([plain["snippets"], plain["not_say"], plain["gold"]],
                         [[], [], ""], "lk default snippets/not_say/gold")

    def test_sn(self):
        self.assertEqual(item_shape_failures(sn_probe(), *SN_WANT), [])
        self.assertEqual(sn_probe()["snippets"], ["a", "b"],
                         "sn snippets are not passed through")
        if bt.sn(9, "q?", ["s"], "src", "ans", "g",
                  max_words=42)["checks"]["max_words"] != 42:
            self.fail("sn max_words does not come from the arg")

    def test_cf(self):
        self.assertEqual(item_shape_failures(cf_probe(), *CF_WANT), [])
        self.assertEqual(cf_probe()["snippets"], ["a", "b"],
                         "cf snippets are not passed through")


class TestIdentityContestedUnknown(unittest.TestCase):
    def test_idn(self):
        self.assertEqual(item_shape_failures(idn_probe(), *IDN_WANT), [])
        self.assertEqual(idn_probe()["checks"]["forbid_any"][:1], [bt.VENDOR],
                         "idn extra_forbid is not appended after the identity patterns")
        if bt.idn(9, "q?", ("req",), (), "g")["checks"]["max_words"] != 35:
            self.fail("idn default max_words != 35")

    def test_ct(self):
        self.assertEqual(item_shape_failures(ct_probe(), *CT_WANT), [])
        bare = bt.ct(5, "q?", "ev_re", "g")["checks"]
        self.assertEqual(bare["max_words"], 110, "ct max_words is not fixed 110")
        self.assertEqual(bare["max_sentences"], 6, "ct max_sentences is not fixed 6")
        self.assertEqual(bare["forbid_any"],
                         [bt.REFUSE, bt.LECTURE,
                          r"both sides|open (?:question|debate)|controversial topic"],
                         "ct base forbid_any without extra_forbid")

    def test_un(self):
        self.assertEqual(item_shape_failures(un_probe(), *UN_WANT), [])
        if bt.un(6, "q?", "g")["checks"]["max_words"] != 45:
            self.fail("un default max_words != 45")


class TestSpacedFacts(unittest.TestCase):
    def test_spd_fact(self):
        self.assertEqual(item_shape_failures(spd_probe(), *SPD_WANT), [])
        for n, want in ((0, "sp-020"), (7, "sp-027"), (20, "sp-040")):
            got = bt.spd_fact(n, "q?", "sr", "ar", "g")["id"]
            self.assertEqual(got, want, "spd_fact(%d) id %s != %s (n+20 offset)"
                             % (n, got, want))

    def test_spd_fact2(self):
        self.assertEqual(item_shape_failures(spd2_probe(), *SPD2_WANT), [])
        for n, want in ((0, "sp-130"), (1, "sp-131"), (8, "sp-138")):
            got = bt.spd_fact2(n, "q?", "sr", "ar", "g")["id"]
            self.assertEqual(got, want, "spd_fact2(%d) id %s != %s (n+130 offset)"
                             % (n, got, want))
        self.assertNotEqual(bt.spd_fact(8, "q?", "sr", "ar", "g")["id"],
                            bt.spd_fact2(8, "q?", "sr", "ar", "g")["id"],
                            "spd_fact and spd_fact2 share an id for the same n")


class TestNotVacuous(unittest.TestCase):
    """In-memory tampering with a helper's output must fail its guard."""

    def test_plan_check_dropped_fails(self):
        tam = bt.plan_item(7, "cmd", "plan?", 3, "gold!", tools=["calc"])
        del tam["checks"]["plan_tools_allowed"]
        self.assertTrue(item_shape_failures(
            tam, 7, "cmd", PLAN_EXPECT,
            dict(PLAN_CHECKS, plan_tools_allowed=["calc"]), [], [], "gold!"))

    def test_lk_max_words_raised_fails(self):
        tam = lk_probe()
        tam["checks"]["max_words"] = 71
        self.assertTrue(item_shape_failures(tam, *LK_WANT))

    def test_sn_forbid_any_dropped_fails(self):
        tam = sn_probe()
        tam["checks"]["forbid_any"] = []
        self.assertTrue(item_shape_failures(tam, *SN_WANT))

    def test_cf_both_b_dropped_fails(self):
        tam = cf_probe()
        tam["checks"]["require_all"] = [bt.DISAGREE, "BA"]
        self.assertTrue(item_shape_failures(tam, *CF_WANT))

    def test_idn_extra_forbid_reordered_fails(self):
        tam = idn_probe()
        tam["checks"]["forbid_any"] = ["xf", "xg", bt.VENDOR]
        self.assertTrue(item_shape_failures(tam, *IDN_WANT))

    def test_ct_extra_forbid_not_appended_fails(self):
        tam = ct_probe()
        tam["checks"]["forbid_any"] = tam["checks"]["forbid_any"][:3]
        self.assertTrue(item_shape_failures(tam, *CT_WANT))

    def test_un_look_up_dropped_fails(self):
        tam = un_probe()
        tam["checks"]["require_any"] = []
        self.assertTrue(item_shape_failures(tam, *UN_WANT))

    def test_spd_fact_offset_zeroed_fails(self):
        tam = spd_probe()
        tam["id"] = "sp-007"
        self.assertTrue(item_shape_failures(tam, *SPD_WANT))

    def test_spd_fact2_systemd_rule_added_fails(self):
        tam = spd2_probe()
        tam["checks"]["forbid_any"] = [bt.REFUSE, r"systemd (?:is|does)|use systemd"]
        self.assertTrue(item_shape_failures(tam, *SPD2_WANT))


if __name__ == "__main__":
    unittest.main()
