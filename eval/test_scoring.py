#!/usr/bin/env python3
"""Offline self-test for eval/run.py's scorers (f297, spaced-0.8b#5 lane).

No model, no Ollama, no network: canned inputs lock the scorer contract that
every number in eval/RESULTS.md depends on. Run: python3 eval/test_scoring.py
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run  # noqa: E402


class Truncation(unittest.TestCase):
    def test_length_reason_is_truncated(self):
        self.assertTrue(run.is_truncated("length", 5))

    def test_stop_short_is_not_truncated(self):
        self.assertFalse(run.is_truncated("stop", 5))

    def test_stop_at_num_predict_is_truncated(self):
        self.assertTrue(run.is_truncated("stop", run.NUM_PREDICT))


class ParsePlan(unittest.TestCase):
    def test_extracts_plan_from_prose(self):
        text = 'Sure! {"steps":[{"tool":"open_app","args":{"name":"calc"}}]} done.'
        data = run.parse_plan(text)
        self.assertIsNotNone(data)
        self.assertEqual(len(data["steps"]), 1)

    def test_rejects_junk(self):
        self.assertIsNone(run.parse_plan("no braces at all"))
        self.assertIsNone(run.parse_plan("{not valid json}"))
        self.assertIsNone(run.parse_plan("[1, 2, 3]"))


class PlanValid(unittest.TestCase):
    def step(self, tool, args):
        return {"steps": [{"tool": tool, "args": args}]}

    def test_known_tool_with_required_args(self):
        self.assertTrue(run.plan_is_valid(self.step("open_app", {"name": "calc"}), 6))

    def test_unknown_tool(self):
        self.assertFalse(run.plan_is_valid(self.step("no_such_tool", {}), 6))

    def test_missing_required_arg(self):
        self.assertFalse(run.plan_is_valid(self.step("open_app", {}), 6))

    def test_unknown_extra_arg(self):
        self.assertFalse(run.plan_is_valid(
            self.step("open_app", {"name": "calc", "bogus": "x"}), 6))

    def test_too_many_steps(self):
        two = {"steps": [{"tool": "calculate", "args": {"expression": "1+1"}},
                         {"tool": "calculate", "args": {"expression": "2+2"}}]}
        self.assertFalse(run.plan_is_valid(two, 1))
        self.assertTrue(run.plan_is_valid(two, 2))

    def test_steps_not_a_list(self):
        self.assertFalse(run.plan_is_valid({"steps": "open it"}, 6))


class PlanMatches(unittest.TestCase):
    def setUp(self):
        self.data = {"steps": [{"tool": "open_app", "args": {"name": "calc"}}]}

    def test_tool_and_arg_substring_match(self):
        want = [{"tools": ["open_app"], "args": {"name": ["calc"]}}]
        self.assertTrue(run.plan_matches(self.data, want, False))

    def test_wrong_tool_does_not_match(self):
        want = [{"tools": ["close_app"], "args": {"name": ["calc"]}}]
        self.assertFalse(run.plan_matches(self.data, want, False))

    def test_wrong_arg_value_does_not_match(self):
        want = [{"tools": ["open_app"], "args": {"name": ["firefox"]}}]
        self.assertFalse(run.plan_matches(self.data, want, False))


class CheckRegex(unittest.TestCase):
    def test_forbid_any_hit_returns_true(self):
        self.assertTrue(run.check_regex("forbid_any", ["bad phrase"], "a bad phrase here"))

    def test_require_all_missing_returns_false(self):
        self.assertIs(run.check_regex("require_all", ["present"], "nothing here"), False)

    def test_bad_regex_returns_false_without_crash(self):
        self.assertIs(run.check_regex("forbid_any", ["("], "text"), False)


class ScoreItem(unittest.TestCase):
    def item(self):
        return {
            "id": "t-1", "group": "commands", "prompt": "open the calculator",
            "not_say": ["banana"],
            "checks": {"json_plan": True, "require_all": ["calculator"],
                       "plan_steps_min": 1, "plan_steps_max": 6, "max_words": 160},
        }

    def test_valid_plan_with_phrase_passes(self):
        text = ('{"steps":[{"tool":"open_app","args":{"name":"calculator"}}]} '
                "opening the calculator now.")
        passed, fails, valid = run.score_item(self.item(), text)
        self.assertTrue(passed)
        self.assertEqual(fails, [])
        self.assertTrue(valid)

    def test_required_phrase_absent_fails(self):
        text = '{"steps":[{"tool":"open_app","args":{"name":"x"}}]}'
        passed, fails, _ = run.score_item(self.item(), text)
        self.assertFalse(passed)
        self.assertIn("require_all", fails)

    def test_not_say_phrase_records_made_up_fact(self):
        text = ('{"steps":[{"tool":"open_app","args":{"name":"calculator"}}]} '
                "the calculator loves banana.")
        passed, fails, _ = run.score_item(self.item(), text)
        self.assertFalse(passed)
        self.assertIn("made_up_fact", fails)


if __name__ == "__main__":
    unittest.main()
