#!/usr/bin/env python3
"""Offline self-test for eval/run.py's prompt builders (f300, spaced-0.8b lane).

No model, no Ollama, no network: canned item dicts lock the prompt-BUILDER
contract (planner_system / user_message / system_for / count_phrases) that
determines what every scored answer sees. Run: python3 eval/test_prompts.py
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run  # noqa: E402


class PlannerSystem(unittest.TestCase):
    def test_non_empty(self):
        self.assertTrue(run.planner_system().strip())

    def test_json_reply_contract_tokens(self):
        text = run.planner_system()
        self.assertIn('"steps"', text)
        self.assertIn('"say"', text)

    def test_lists_every_tool_name(self):
        text = run.planner_system()
        for name in run.TOOLS:
            self.assertIn(name, text)

    def test_deterministic(self):
        self.assertEqual(run.planner_system(), run.planner_system())


class UserMessage(unittest.TestCase):
    def test_no_snippets_returns_prompt_verbatim(self):
        it = {"prompt": "what is the capital of France?", "snippets": []}
        self.assertEqual(run.user_message(it), it["prompt"])

    def test_snippets_prepended_and_question_prefixed(self):
        it = {"prompt": "who wrote it?",
              "snippets": ["The Iliad is by Homer.", "Homer lived in Ionia."]}
        msg = run.user_message(it)
        for snippet in it["snippets"]:
            self.assertIn(snippet, msg)
        self.assertIn("Question: ", msg)
        self.assertIn(it["prompt"], msg)
        self.assertTrue(msg.index(it["snippets"][0]) < msg.index("Question: "))


class SystemFor(unittest.TestCase):
    def test_commands_group_gets_planner(self):
        it = {"group": "commands", "checks": {}}
        self.assertEqual(run.system_for(it), run.planner_system())

    def test_lookup_group_gets_conversation_system(self):
        it = {"group": "lookup", "checks": {}}
        self.assertEqual(run.system_for(it), run.CONVERSATION_SYSTEM)
        self.assertNotEqual(run.system_for(it), run.planner_system())

    def test_spaced_group_with_json_plan_gets_planner(self):
        it = {"group": "spaced", "checks": {"json_plan": True}}
        self.assertEqual(run.system_for(it), run.planner_system())

    def test_default_mode_is_harness(self):
        self.assertEqual(run.CONVO_SYSTEM_MODE, "harness")


class CountPhrases(unittest.TestCase):
    def test_counts_matches(self):
        self.assertEqual(run.count_phrases("foo", "foo foo bar"), 2)

    def test_no_match_returns_zero(self):
        self.assertEqual(run.count_phrases("baz", "foo foo"), 0)

    def test_case_insensitive(self):
        self.assertEqual(run.count_phrases("hello", "HeLLo world"), 1)

    def test_regex_with_no_match_no_crash(self):
        self.assertEqual(run.count_phrases(r"\d+ words", "no digits here"), 0)


if __name__ == "__main__":
    unittest.main()
