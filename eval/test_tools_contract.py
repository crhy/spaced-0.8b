#!/usr/bin/env python3
"""Hermetic contract guard for the tool registry eval/run.py::TOOLS (f306).

TOOLS is the schema plan_is_valid scores against and the tool list
planner_system() feeds the model: a required arg missing from a tool's known
list rejects EVERY valid plan for it, so an item fails forever with no error.
Locks the registry shape, arg/description sanity, that every testset
plan_expect is reachable through plan_is_valid, and that the planner prompt
lists every tool/press key. Tamper self-tests prove it is not vacuous.
Hermetic: no model, Ollama, network or file writes. Run: python3 eval/test_tools_contract.py
"""
import json, os, re, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as rn  # noqa: E402

NAME_RE = re.compile(r"^[a-z_]+$")
N_TOOLS = N_KEYS = 33
N_ITEMS, N_ENTRIES = 58, 71


def committed_items():
    with open(os.path.join(HERE, "testset.jsonl"), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def shape_failures(tools, keys):
    f = []
    if len(tools) != N_TOOLS:
        f.append("TOOLS has %d entries, want %d" % (len(tools), N_TOOLS))
    if any(not NAME_RE.match(n) for n in tools):
        f.append("a tool name is not ^[a-z_]+$")
    if len(keys) != N_KEYS:
        f.append("PRESS_KEYS has %d entries, want %d" % (len(keys), N_KEYS))
    if any(not k or k != k.lower() for k in keys):
        f.append("a press key is empty or not lowercase")
    if len(set(keys)) != len(keys):
        f.append("duplicate press key")
    return f


def schema_failures(tools):
    f = []
    for name, (known, req, desc) in tools.items():
        if not set(req) <= set(known):
            f.append("%s: required %s not in known %s" % (name, req, known))
        if any(not a or a != a.strip() for a in known):
            f.append("%s: empty arg name" % name)
        if len(set(known)) != len(known):
            f.append("%s: duplicate arg name" % name)
        if not desc or not desc.strip():
            f.append("%s: empty description" % name)
    if len({t[2] for t in tools.values()}) != len(tools):
        f.append("two tools share a description")
    return f


def expectation_failures(items, tools):
    f, expected, n_items, n_entries = [], set(), 0, 0
    for it in items:
        pe = it["checks"].get("plan_expect")
        if not pe:
            continue
        n_items += 1
        for want in pe:
            n_entries += 1
            for name in want["tools"]:
                expected.add(name)
                if name not in tools:
                    f.append("%s: plan_expect names unknown tool %s" % (it["id"], name))
                    continue
                for key in want["args"]:
                    if key not in tools[name][0]:
                        f.append("%s: %s arg %s not a known arg of %s" % (it["id"], name, key, name))
    if (n_items, n_entries) != (N_ITEMS, N_ENTRIES):
        f.append("plan_expect %d items / %d entries, want %d/%d" % (n_items, n_entries, N_ITEMS, N_ENTRIES))
    if expected != set(tools):
        f.append("expected tools %s missing from plan_expect" % sorted(set(tools) - expected))
    return f


def prompt_failures(prompt, tools, keys):
    if not prompt or not prompt.strip():
        return ["planner_system() is empty"]
    f = [n for n in tools if n not in prompt]
    f += ["missing press key %r" % k for k in keys if k not in prompt]
    return ["planner prompt missing %s" % x for x in f]


class _ItemsCase(unittest.TestCase):
    def setUp(self):
        self.items = committed_items()


class TestToolsContract(_ItemsCase):
    def test_registry_shape(self):
        self.assertEqual(shape_failures(rn.TOOLS, rn.PRESS_KEYS), [])

    def test_schema_sanity(self):
        self.assertEqual(schema_failures(rn.TOOLS), [])

    def test_expectation_reachability(self):
        self.assertEqual(expectation_failures(self.items, rn.TOOLS), [])

    def test_prompt_completeness(self):
        prompt = rn.planner_system()
        self.assertEqual(prompt_failures(prompt, rn.TOOLS, rn.PRESS_KEYS), [])
        self.assertTrue(prompt.strip())
        self.assertEqual(len(prompt), len(rn.planner_system()))


class TestValidatorSemantics(unittest.TestCase):
    def _valid(self, args):
        return rn.plan_is_valid({"steps": [{"tool": "open_app", "args": args}]}, 6)

    def test_accepts_known_tool_with_required_args(self):
        self.assertTrue(self._valid({"name": "calc"}))

    def test_rejects_unknown_extra_arg(self):
        self.assertFalse(self._valid({"name": "c", "bogus": "x"}))

    def test_rejects_missing_required_arg(self):
        self.assertFalse(self._valid({}))

    def test_rejects_tool_not_in_registry(self):
        self.assertFalse(rn.plan_is_valid(
            {"steps": [{"tool": "no_such_tool", "args": {}}]}, 6))



class TestNotVacuous(_ItemsCase):
    """In-memory tampering must make the guard fail; nothing is committed."""

    def test_drop_required_from_known_list_fails(self):
        tam = dict(rn.TOOLS)
        known, req, desc = tam["open_app"]
        tam["open_app"] = ([a for a in known if a != "name"], req, desc)
        self.assertTrue(schema_failures(tam))

    def test_rename_expect_tool_fails(self):
        tam = json.loads(json.dumps(self.items))
        for it in tam:
            pe = it["checks"].get("plan_expect")
            if pe and pe[0]["tools"]:
                pe[0]["tools"] = ["no_such_tool"]
                break
        self.assertTrue(expectation_failures(tam, rn.TOOLS))

    def test_prompt_missing_tool_fails(self):
        self.assertTrue(prompt_failures(
            rn.planner_system().replace("open_app", "", 1), rn.TOOLS, rn.PRESS_KEYS))

    def test_duplicated_description_fails(self):
        tam = dict(rn.TOOLS)
        a, b = list(tam)[:2]
        tam[b] = (tam[b][0], tam[b][1], tam[a][2])
        self.assertTrue(schema_failures(tam))


if __name__ == "__main__":
    unittest.main()
