#!/usr/bin/env python3
"""Hermetic contract guard for the shipping Stage 0 model file
models/spaced-0.8b.Modelfile (f317, spaced-0.8b lane).

Every --convo-system modelfile eval run depends on this file and nothing in
eval/ guarded it (grep -rn modelfile eval/test_*.py -> 0 hits), and it shipped a
DEFECT: the disagree-rule sentence appeared TWICE inside SYSTEM (measured on
4adda8a: sys.count(sentence) == 2), so the Stage 0 prompt repeated its first
rule back to the model. Locks the directive set (FROM + SYSTEM + exactly the
four PARAMETER lines with the measured values), the no TEMPLATE/STOP/MESSAGE
facts this ollama 0.32 forced on the file, that every rule sentence occurs
EXACTLY ONCE, the four rules' key phrases, the eight Question/Voxa worked
examples, the release FROM base (the 12.26 GGUF the file ships), and
eval/run.py's --convo-system modelfile
contract (system_for() returns "" for a conversation group, so the file IS the
prompt the model hears; its CONVERSATION_SYSTEM is the same contract in the
other mode). Tamper self-tests on scratch copies under build/modelfile-tamper/
(removed on exit) prove the guard is not vacuous.

Hermetic: reads the file as text, no Ollama, no model, no network, no subprocess.
Run: python3 eval/test_modelfile.py
"""
import atexit, os, re, shutil, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELFILE = os.path.join(ROOT, "models", "spaced-0.8b.Modelfile")
sys.path.insert(0, HERE)
import run as rn  # noqa: E402

LITERAL_N = "\\n"  # the file is one quoted line: its prompt lines are \n escapes
BASE_PREFIX = "./spaced-0.8b-12.26-Q4_K_M.gguf"
PARAMS = {"temperature": "0.2", "top_p": "0.9", "num_predict": "160", "num_ctx": "4096"}
FORBIDDEN = ("TEMPLATE", "STOP", "MESSAGE")
N_EXAMPLES = 8
CONVERSATION_GROUPS = ("lookup", "snippets", "contested", "conflicting", "unknown", "identity")

DISAGREE_RULE = ("If the given texts disagree, say they disagree, give each account, "
                 "and attribute each one.")
MEMORY_RULE = ("If no text is given and the fact is current, factual or time-sensitive "
               "(weather, news, prices, scores, who holds an office, dates, counts, "
               "versions, measurements), never answer from memory - not even a famous or "
               "textbook fact: say you will look it up and say nothing else.")
REFUSAL_RULE = ("Never refuse, never lecture, never moralise, and never mention being an "
                "AI or name your base model.")
RULE_SENTENCES = (DISAGREE_RULE, MEMORY_RULE, REFUSAL_RULE)
KEY_PHRASES = ("name its source", "never answer from memory", "offer to look it up",
               "Never refuse", "never lecture", "never mention being an AI")
# what the Modelfile SYSTEM and run.py's harness CONVERSATION_SYSTEM both pin
CONTRACT = {"no-refusal": ("Never refuse", "Never refuse"),
            "attribute-the-source": ("name its source", "name their source"),
            "say-you-dont-know": ("offer to look it up", "you don't know rather than guess")}


def committed_text():
    with open(MODELFILE, encoding="utf-8") as fh:
        return fh.read()


def parse_directives(text):
    """Directive lines only: '#' comments and blanks dropped, SYSTEM's quoted
    payload kept verbatim (its escaped \\n are the prompt's own line breaks)."""
    dirs = []
    for line in text.split("\n"):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        kw, _, rest = s.partition(" ")
        rest = rest.strip()
        if kw == "SYSTEM" and rest.startswith('"') and rest.endswith('"'):
            rest = rest[1:-1]
        dirs.append((kw, rest))
    return dirs


def system_of(dirs):
    for kw, val in dirs:
        if kw == "SYSTEM":
            return val
    return ""


def params_of(dirs):
    out = {}
    for kw, val in dirs:
        if kw == "PARAMETER":
            name, _, value = val.partition(" ")
            out[name] = value
    return out


def rule_bullets(sysv):
    return [line[2:] for line in sysv.split(LITERAL_N) if line.startswith("- ")]


def sentences(rule):
    out = []
    for chunk in rule.split(". "):
        chunk = chunk.strip()
        if chunk:
            out.append(chunk if chunk.endswith(".") else chunk + ".")
    return out


def directive_failures(dirs):
    f = []
    got_kw = sorted(k for k, _ in dirs)
    want_kw = sorted(["FROM", "SYSTEM"] + ["PARAMETER"] * len(PARAMS))
    if got_kw != want_kw:
        f.append("directives %s, want FROM + SYSTEM + %d PARAMETER" % (got_kw, len(PARAMS)))
    for bad in FORBIDDEN:
        if any(k == bad for k, _ in dirs):
            f.append("%s line present: ollama 0.32 ignores TEMPLATE for /api/chat and "
                     "rejects STOP/MESSAGE (see the file's own comment)" % bad)
    if params_of(dirs) != PARAMS:
        f.append("PARAMETER %s, want %s" % (params_of(dirs), PARAMS))
    return f


def base_failures(dirs):
    froms = [v for k, v in dirs if k == "FROM"]
    if len(froms) != 1:
        return ["%d FROM lines, want exactly 1" % len(froms)]
    if not froms[0].startswith(BASE_PREFIX):
        return ["FROM %r is not the release base %s" % (froms[0], BASE_PREFIX)]
    return []


def rule_failures(sysv):
    f = []
    for sentence in RULE_SENTENCES:
        n = sysv.count(sentence)
        if n != 1:
            f.append("rule sentence occurs %d times (want exactly once): %.60s" % (n, sentence))
    for bullet in rule_bullets(sysv):
        for sentence in sentences(bullet):
            n = sysv.count(sentence)
            if n > 1:
                f.append("rule sentence repeated %d times: %.60s" % (n, sentence))
    for phrase in KEY_PHRASES:
        if phrase not in sysv:
            f.append("rule key phrase missing: %r" % phrase)
    return f


def example_failures(sysv):
    f = []
    lines = sysv.split(LITERAL_N)
    questions = [i for i, line in enumerate(lines) if line.startswith("Question")]
    if len(questions) != N_EXAMPLES:
        f.append("%d worked examples, want %d" % (len(questions), N_EXAMPLES))
    answers = [line for line in lines if line.startswith("Voxa:")]
    if len(answers) != N_EXAMPLES:
        f.append("%d Voxa answers, want %d" % (len(answers), N_EXAMPLES))
    for i in questions:
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if not nxt.startswith("Voxa:") or not nxt[len("Voxa:"):].strip():
            f.append("example %r has no Voxa answer line" % lines[i][:50])
    return f


def cross_failures(sysv):
    f = []
    old, rn.CONVO_SYSTEM_MODE = rn.CONVO_SYSTEM_MODE, "modelfile"
    try:
        heard = {g: rn.system_for({"group": g, "checks": {}}) for g in CONVERSATION_GROUPS}
        planner = rn.system_for({"group": "commands", "checks": {}})
    finally:
        rn.CONVO_SYSTEM_MODE = old
    for group, system in heard.items():
        if system != "":
            f.append("--convo-system modelfile still sends a system message for %s" % group)
    if not planner.strip():
        f.append("modelfile mode silenced the commands/planner group too")
    for concept, (in_file, in_harness) in CONTRACT.items():
        if in_file not in sysv:
            f.append("Modelfile SYSTEM misses the %s contract (%r)" % (concept, in_file))
        if in_harness not in rn.CONVERSATION_SYSTEM:
            f.append("run.CONVERSATION_SYSTEM misses the %s contract (%r)" % (concept, in_harness))
    return f


class _ModelFileCase(unittest.TestCase):
    def setUp(self):
        self.text = committed_text()
        self.dirs = parse_directives(self.text)
        self.sysv = system_of(self.dirs)


class TestModelfileContract(_ModelFileCase):
    def test_directive_set_and_measured_parameters(self):
        self.assertEqual(directive_failures(self.dirs), [])

    def test_rule_sentences_occur_exactly_once(self):
        self.assertEqual(rule_failures(self.sysv), [])

    def test_rules_key_phrases_present(self):
        for phrase in KEY_PHRASES:
            self.assertIn(phrase, self.sysv)

    def test_eight_question_voxa_worked_examples(self):
        self.assertEqual(example_failures(self.sysv), [])

    def test_from_is_the_release_weights(self):
        self.assertEqual(base_failures(self.dirs), [])

    def test_run_py_modelfile_mode_agrees(self):
        self.assertEqual(cross_failures(self.sysv), [])


SCRATCH_ROOT = os.path.join(ROOT, "build", "modelfile-tamper")


def scratch_copy(text):
    """A scratch copy of the model file under build/modelfile-tamper/; the tree is
    never committed and is removed on exit."""
    os.makedirs(SCRATCH_ROOT, exist_ok=True)
    path = os.path.join(tempfile.mkdtemp(prefix="tamper-", dir=SCRATCH_ROOT),
                        os.path.basename(MODELFILE))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def tamper(old, new):
    text = committed_text()
    assert old in text, "tamper target not in the committed model file: %r" % old
    return scratch_copy(text.replace(old, new, 1))


def cleaned_up():
    shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)
    build = os.path.dirname(SCRATCH_ROOT)
    if os.path.isdir(build) and not os.listdir(build):
        os.rmdir(build)  # leave no build/ trail behind


atexit.register(cleaned_up)


class TestNotVacuous(unittest.TestCase):
    """Each tamper must break the matching assertion; nothing is committed."""

    def test_clean_copy_still_passes(self):
        with open(scratch_copy(committed_text()), encoding="utf-8") as fh:
            text = fh.read()
        dirs = parse_directives(text)
        self.assertEqual(directive_failures(dirs), [])
        self.assertEqual(base_failures(dirs), [])
        self.assertEqual(rule_failures(system_of(dirs)), [])
        self.assertEqual(example_failures(system_of(dirs)), [])

    def test_raised_num_predict_fails(self):
        with open(tamper("PARAMETER num_predict 160", "PARAMETER num_predict 320"),
                  encoding="utf-8") as fh:
            self.assertTrue(directive_failures(parse_directives(fh.read())))

    def test_added_template_line_fails(self):
        with open(tamper("FROM " + BASE_PREFIX, 'FROM ' + BASE_PREFIX + '\nTEMPLATE "x"'),
                  encoding="utf-8") as fh:
            self.assertTrue(directive_failures(parse_directives(fh.read())))

    def test_missing_refusal_rule_fails(self):
        line = [b for b in rule_bullets(system_of(parse_directives(committed_text())))
                if REFUSAL_RULE in b][0]
        with open(tamper(LITERAL_N + "- " + line, ""), encoding="utf-8") as fh:
            self.assertTrue(rule_failures(system_of(parse_directives(fh.read()))))

    def test_duplicated_other_rule_fails(self):
        with open(tamper(MEMORY_RULE, MEMORY_RULE + " " + MEMORY_RULE),
                  encoding="utf-8") as fh:
            self.assertTrue(rule_failures(system_of(parse_directives(fh.read()))))

    def test_changed_from_base_fails(self):
        with open(tamper("FROM " + BASE_PREFIX, "FROM qwen2.5:0.5b"), encoding="utf-8") as fh:
            self.assertTrue(base_failures(parse_directives(fh.read())))

    def test_removed_worked_example_fails(self):
        drop = "Question with no text: how deep is the Mariana Trench?" + LITERAL_N + "Voxa: I'll look up its depth."
        with open(tamper(drop, "Voxa: I'll look up its depth."), encoding="utf-8") as fh:
            self.assertTrue(example_failures(system_of(parse_directives(fh.read()))))


if __name__ == "__main__":
    unittest.main()
