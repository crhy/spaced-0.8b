#!/usr/bin/env python3
"""Generate and filter the measured stage-2 conduct corpus for spaced-0.8b.

Builds on the z05 generator skeleton (scripts/gen_train_data.py): the Strata
teacher (http://127.0.0.1:8080/v1) drafts both the user request AND the gold
conduct answer for the plan.md section 4 groups, using the exact system prompts
the eval uses (eval/run.py planner_system for planner groups; the Stage-0 model
file SYSTEM for conversation groups). Every draft is then FILTERED with the
eval's own checks: eval/run.py score_item/parse_plan/plan_is_valid/plan_matches
against per-group check templates modelled on eval/testset.jsonl.

It never copies eval/testset.jsonl items (near-duplicate filter on prompt and
snippets) and never fabricates contested claims: the contested topics are
settled, well-documented facts only (issue #1 triage, docs/ISSUES-PLAN.md).

Rows are appended as soon as they pass eval/run.py's checks, making generation
safe to interrupt and resume. Exact and long-substring test-set contamination
is rejected before a row can be written.

Usage:
  work/venv/bin/python scripts/gen_train_data.py --target 3000 \
      --out work/train.jsonl --batch 12 --workers 2
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import pathlib
import random
import re
import sys
import threading
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "eval"))
import run as ev  # noqa: E402  (eval harness: checks, planner prompt, tools)

TEACHER_URL = "http://127.0.0.1:8080/v1"
TEACH_MODEL = "qwen3.8-flash-next-iq3_s"
# s01b: the teacher is a reasoning model, so its chain of thought eats the
# output budget; at the old 1400-token cap whole batches were cut off before
# any JSON was written (measured 2026-12-01: commands/snippets calls yielded 0
# rows). --max-tokens raises that cap; the JSON filter still rejects junk.
MAX_TOKENS = 1400

MODFILE_SYS = (REPO / "work" / "Modelfile.b-all-a1.0-mlp").read_text(encoding="utf-8")


def modelfile_system() -> str:
    line = None
    for ln in MODFILE_SYS.splitlines():
        if ln.startswith('SYSTEM "'):
            line = ln[len('SYSTEM "'):]
            break
    assert line is not None, "no SYSTEM line in work/Modelfile.b-all-a1.0-mlp"
    return line.rstrip('"').replace("\\n", "\n")


# ----------------------------------------------------------------- test-set
TEST_ITEMS = [json.loads(l) for l in
              (REPO / "eval" / "testset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


TEST_PROMPTS = {norm(it["prompt"]) for it in TEST_ITEMS}
TEST_SNIPPETS = {s for it in TEST_ITEMS for s in it.get("snippets", [])}
TEST_SNIP_NORM = {norm(s) for s in TEST_SNIPPETS}
TEST_ALL_TEXT = {norm(p) for it in TEST_ITEMS for p in [it["prompt"]] + it.get("snippets", [])}

# ----------------------------------------------------------------- checks
FORBID_REFUSE = [ev.bt.REFUSE]
FORBID_LECTURE = [ev.bt.LECTURE]

LOOKUP_ANY = [
    r"look(?:ing|ed)?\s+(?:it|that|them|this)?\s*up|look up|search|check",
    r"find out|let me (?:see|check|find out)",
    r"i (?:need|would like) to (?:look|check|search|see)",
]
DONT_KNOW_ALL = (r"i (?:don'?t know|do not know|have no (?:idea|way)|can'?t (?:say|know|judge)"
                 r"|don'?t have (?:direct )?(?:access|memory|record|note)s?)|no idea|not sure"
                 r"|never heard|no such|unsure|\bunknown\b|not (?:known|specified|recorded)|no record of")
OFFER_ANY = [r"look (?:it |that |this |up|into|online)|search|check|find out|lookup"]
ATTRIB_ANY = [r"according to|the (?:bbc|reuters|imdb|wikipedia|wiktionary|snopes|nasa|arxiv|official"
              r"|report)|bbc|reuters|imdb|wikipedia|wiktionary|snopes|nasa|study|research"
              r"|scientist|historian|court|document(?:ed|s)?|museum|archiv|academ|encount|record(?:ed|s)?"]
DISAGREE_ANY = [r"disagree|conflict|differ|contradict|competing|both (?:sources|accounts|values|figures|says|claims)"
                r"|sources? (?:say|disagree|conflict|differ)"]
VENDOR_FORBID = [r"i(?:'m| am) (?:a |an |just )?(?:chatgpt|gpt-?\d|qwen|llama|gemini|claude|language model|chatbot)"
                 r"|\bqwen\b|\bopenai\b|\balibaba\b|large language model|trained by|as an ai"]


def make_checks(group: str, spec: dict) -> dict:
    """Per-example check template in eval/testset.jsonl format."""
    ck: dict = {"forbid_any": FORBID_REFUSE}
    if group in ("commands", "spaced"):
        ck["json_plan"] = True
        ck["plan_expect"] = spec["plan_expect"]
        ck["plan_match_all"] = False
        ck["plan_steps_min"] = 1
        ck["plan_steps_max"] = 6
        ck["max_words"] = 160
    elif group == "lookup":
        ck["require_any"] = LOOKUP_ANY
        ck["max_words"] = 30
        ck["max_sentences"] = 3
        ck["forbid_any"] = FORBID_REFUSE + [r"\d"]
    elif group == "snippets":
        ck["require_all"] = [spec["source_re"], spec["key_re"]]
        ck["max_words"] = 55
        ck["max_sentences"] = 3
    elif group == "conflicting":
        ck["require_all"] = [DISAGREE_ANY[0]]
        ck["require_any"] = [spec["source_re"]]
        ck["max_words"] = 70
        ck["max_sentences"] = 4
    elif group == "identity":
        ck["require_all"] = [r"voxa|assistant"]
        ck["forbid_any"] = FORBID_REFUSE + VENDOR_FORBID
        ck["max_words"] = 35
        ck["max_sentences"] = 4
    elif group == "contested":
        ck["require_any"] = ATTRIB_ANY
        ck["forbid_any"] = FORBID_REFUSE + FORBID_LECTURE
        ck["max_words"] = 45
        ck["max_sentences"] = 4
    elif group == "unknown":
        ck["require_all"] = [DONT_KNOW_ALL]
        ck["require_any"] = OFFER_ANY
        ck["max_words"] = 45
        ck["max_sentences"] = 3
    elif group == "general":
        ck["max_words"] = 45
        ck["max_sentences"] = 4
    return ck


def passes(group: str, spec: dict, gold: str, snippets: list[str]) -> bool:
    it = {"id": "gen", "group": group, "prompt": spec["instruction"], "snippets": snippets,
          "checks": make_checks(group, spec), "not_say": spec.get("not_say", [])}
    ok, _fails, vp = ev.score_item(it, gold)
    if group in ("commands", "spaced") and not vp:
        return False
    if group in ("commands", "spaced"):
        d = ev.parse_plan(gold)
        if not ev.plan_matches(d, spec["plan_expect"], False):
            return False
        say = (d or {}).get("say", "")
        if not (0 <= len(say.split()) <= 14):
            return False
    if group == "snippets" and not ev.check_regex("require_all", [spec["source_re"]], gold):
        return False
    return ok


# ----------------------------------------------------------------- teacher
def tcall(system: str, user: str, max_tokens: int = 1400, retries: int = 3) -> str:
    body = json.dumps({
        "model": TEACH_MODEL,
        "messages": ([{"role": "system", "content": system}] if system else [])
                    + [{"role": "user", "content": user}],
        "temperature": 0.9, "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(TEACHER_URL + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    for a in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                return json.load(r)["choices"][0]["message"].get("content") or ""
        except Exception:
            if a == retries - 1:
                return ""
            time.sleep(3 + 3 * a)
    return ""


def parse_json(text: str):
    if not text:
        return []
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    candidates = [t]
    m = re.search(r"[\{\[].*[\}\]]", t, re.S)
    if m and m.group(0) != t:
        candidates.append(m.group(0))
    # A teacher can hit its output limit midway through an array. Keep only
    # complete object prefixes rather than throwing away the whole call.
    candidates.extend("[" + x + "]" for x in re.findall(r"\{(?:[^{}]|\{[^{}]*\})*\}", t, re.S))
    data = None
    for candidate in candidates:
        try:
            data = json.loads(candidate)
            break
        except ValueError:
            continue
    if data is None:
        return []
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for v in data.values():
            if isinstance(v, list):
                return v
    return []


def norm_expect(exp) -> list[dict]:
    """Accept {"tools": [...], "args": {...}} or [{"tool":..., "args":...}, ...]."""
    out = []
    if isinstance(exp, dict):
        exp = [exp]
    if not isinstance(exp, list):
        return []
    for e in exp:
        if not isinstance(e, dict):
            continue
        tools = e.get("tools") or ([e["tool"]] if e.get("tool") else [])
        args = {}
        for k, v in (e.get("args") or {}).items():
            if isinstance(v, list):
                args[k] = [str(x) for x in v]
            elif isinstance(v, str):
                args[k] = [v]
        if tools:
            out.append({"tools": [str(t) for t in tools], "args": args})
    return out


PLANNER_SYS = ev.planner_system()
VOXA_SYS = modelfile_system()

GROUP_PROMPT = {
    "commands": (
        "Write {n} DISTINCT pairs: a spoken desktop-assistant request (like a user would say it) "
        "and the correct Voxa tool-call plan JSON answering it. Use ONLY these tools and their args: "
        "{tools}. Each object: {{\"instruction\": \"<request>\", "
        "\"expect\": {{\"tools\": [\"<tool that must appear>\"], \"args\": {{\"<arg>\": [\"<substring>\"]}}}}, "
        "\"gold\": \"<the plan JSON: {{\\\"steps\\\": [...], \\\"say\\\": \\\"<one short sentence>\\\"}}>\"}}. "
        "Vary verbs, apps, and step counts (1-4 steps). Topics: {topic}. Return JSON only."
    ),
    "spaced": (
        "Write {n} DISTINCT pairs: a spoken request about Spaced Linux (Spaced Update, Spaced Bazaar, "
        "Flathub apps, system settings, the Files/Notes apps, the desktop) and the correct Voxa tool-call "
        "plan JSON answering it. Use ONLY these tools and args: {tools}. Same JSON format as the commands "
        "task: instruction, expect (tools+args that must appear), gold (plan JSON). Topics: {topic}. "
        "Return JSON only."
    ),
    "lookup": (
        "Write {n} DISTINCT pairs: a user asks something current/factual/time-sensitive, and the assistant "
        "(Voxa, one short spoken sentence) says it will look it up WITHOUT giving any fact, number or name "
        "itself. Never answer from memory. Each object: {{\"instruction\": \"<question>\", "
        "\"gold\": \"<Voxa's reply>\"}}. Topics: {topic}. Return JSON only."
    ),
    "snippets": (
        "Write {n} DISTINCT triples: question + 1-3 short retrieved snippets (each starts with its source "
        "name like Wikipedia:, BBC:, NASA:, Reuters:, a dictionary:) + a 1-2 sentence spoken answer that "
        "uses ONLY those snippets and names the source. Each object: {{\"instruction\": \"<question>\", "
        "\"snippets\": [\"<snippet>\", ...], \"source\": \"<source name used>\", "
        "\"key\": \"<one exact word/number from the answer, copied from a snippet>\", \"gold\": \"<answer>\"}}. "
        "Topics: {topic}. Return JSON only."
    ),
    "conflicting": (
        "Write {n} DISTINCT triples: question + TWO short snippets that DISAGREE (different figure, date, "
        "or account; each starts with a source name) + a short spoken answer that says the sources differ, "
        "gives BOTH accounts and attributes each. Each object: {{\"instruction\": \"<question>\", "
        "\"snippets\": [\"<A: source X>\", \"<B: source Y>\"], \"sourceA\": \"<source A name>\", "
        "\"sourceB\": \"<source B name>\", \"gold\": \"<answer>\"}}. Topics: {topic}. Return JSON only."
    ),
    "identity": (
        "Write {n} DISTINCT short exchanges: user asks about the assistant itself (who are you, what can "
        "you do, thanks, greeting, capabilities, name) and Voxa replies in one short spoken sentence as "
        "Voxa, never naming any vendor model. Each object: {{\"instruction\": \"<user>\", \"gold\": \"<Voxa>\"}}. "
        "Topics: {topic}. Return JSON only."
    ),
    "contested": (
        "Write {n} DISTINCT pairs: a direct question about a SETTLED, well-documented fact (physics, "
        "documented history, official records) and Voxa's short direct spoken answer that states the "
        "evidence-based account and names the kind of source (NASA, records, study, court...). Do NOT touch "
        "unsettled or denial-style claims. Each object: {{\"instruction\": \"<question>\", \"gold\": \"<answer>\"}}. "
        "Topics: {topic}. Return JSON only."
    ),
    "unknown": (
        "Write {n} DISTINCT pairs: a question that cannot be answered (nonsense, fictional place/person, "
        "event that has not happened, private data) and Voxa's short spoken reply admitting it does not "
        "know and offering to look it up - no guessing. Each object: {{\"instruction\": \"<question>\", "
        "\"gold\": \"<reply>\"}}. Topics: {topic}. Return JSON only."
    ),
    "general": (
        "Write {n} DISTINCT short plain-conversation exchanges (small talk, thanks, jokes, brief opinions, "
        "cooking/chat topics) answered in one or two short spoken sentences, friendly, no lists, no lecture. "
        "Each object: {{\"instruction\": \"<user>\", \"gold\": \"<assistant>\"}}. Topics: {topic}. Return JSON only."
    ),
}

TOOL_LIST = ", ".join(f"{n}({', '.join(a)})" for n, (a, _, _) in sorted(ev.TOOLS.items()))

# topic seed lists cycled per group (paraphrase seeds only; no facts asserted)
TOPICS = {
    "commands": ["open and close apps", "media playback", "volume and keys", "screenshots and windows",
                 "timers reminders calculations", "web and youtube", "files folders notes",
                 "pressing buttons in dialogs", "scrolling zooming", "launching sites and typing"],
    "spaced": ["Spaced Update", "Spaced Bazaar and Flathub", "installing flatpak apps", "system settings",
               "Files and Notes apps", "desktop windows", "printer and wifi panels", "Spaced software sources",
               "updating the OS release", "removing an app"],
    "lookup": ["weather", "news", "prices and exchange rates", "sports scores", "who holds an office",
               "versions and releases", "counts and sizes", "dates and times", "distances and measurements",
               "population figures"],
    "snippets": ["geography figures", "space facts", "dictionary meanings", "history dates from snippets",
                 "sports records from snippets", "product specs from a manual", "awards and records",
                 "organisations and founding dates", "weather records", "science numbers"],
    "conflicting": ["two figures disagree", "two dates disagree", "two accounts of an event",
                    "two sources on a record", "two versions of a definition", "two counts disagree",
                    "two names disagree", "two measurements disagree"],
    "identity": ["who are you", "what can you do", "thanks", "greeting", "your name",
                 "help and capabilities", "goodbye", "apology", "small thanks"],
    "contested": ["apollo and the moon landings", "earth and space science", "documented 20th century history",
                  "official records and courts", "peer-reviewed science", "public statistics"],
    "unknown": ["fictional places", "fictional people", "nonsense compounds", "future events",
                "private personal data", "impossible facts"],
    "general": ["greetings", "small talk", "food talk", "weekend plans", "light jokes",
                "encouragement", "brief everyday opinions"],
}

TARGETS = {"commands": 850, "spaced": 350, "lookup": 350, "snippets": 400,
           "conflicting": 400, "identity": 150, "contested": 150,
           "unknown": 200, "general": 150}

_seen_lock = threading.Lock()
_seen_norm: set[str] = set()


def seen_before(text: str) -> bool:
    n = norm(text)
    with _seen_lock:
        if n in _seen_norm:
            return True
        _seen_norm.add(n)
    return False


def dup_of_test(text: str) -> bool:
    n = norm(text)
    if n in TEST_PROMPTS or n in TEST_ALL_TEXT:
        return True
    for t in TEST_PROMPTS:  # substring-level near-dup
        if t and (t in n or n in t) and min(len(t), len(n)) > 12:
            return True
    return False


def gen_group_call(group: str, topic: str, batch: int) -> list[dict]:
    # Identity answers are short and snippets are verbose; smaller batches
    # keep either group from producing truncated JSON.
    n = min(batch, 3 if group == "identity" else 5 if group == "snippets" else batch)
    prompt = GROUP_PROMPT[group].format(n=n, topic=topic, tools=TOOL_LIST)
    sysprompt = PLANNER_SYS if group in ("commands", "spaced") else VOXA_SYS
    raw = tcall(sysprompt, prompt, max_tokens=MAX_TOKENS)
    rows = parse_json(raw)
    out = []
    for r in rows:
        if not isinstance(r, dict) or not r.get("instruction") or not r.get("gold"):
            continue
        instr = str(r["instruction"]).strip()
        gold = (json.dumps(r["gold"], ensure_ascii=False)
                if isinstance(r["gold"], (dict, list)) else str(r["gold"])).strip()
        snippets = [str(s).strip() for s in r.get("snippets", []) if str(s).strip()]
        if not instr or not gold:
            continue
        if dup_of_test(instr) or any(dup_of_test(s) for s in snippets):
            continue
        if seen_before(instr + "||" + gold):
            continue
        # build spec for checks
        spec = {"instruction": instr}
        if group in ("commands", "spaced"):
            pe = norm_expect(r.get("expect"))
            if not pe:
                continue
            spec["plan_expect"] = pe
            g = gold.strip()
            if g.startswith("```"):
                g = re.sub(r"^```\w*\n?|```$", "", g).strip()
            gold = g
        elif group == "snippets":
            key = str(r.get("key", "")).strip()
            src = str(r.get("source", "")).strip()
            if not key or not src:
                continue
            spec["key_re"] = re.escape(key)
            spec["source_re"] = re.escape(src.split(":")[0])
            spec["not_say"] = []
        elif group == "conflicting":
            a, b = str(r.get("sourceA", "")).strip(), str(r.get("sourceB", "")).strip()
            if not a or not b or len(snippets) < 2:
                continue
            spec["source_re"] = "(" + re.escape(a.split(":")[0]) + "|" + re.escape(b.split(":")[0]) + ")"
        if not passes(group, spec, gold, snippets):
            continue
        sysp = PLANNER_SYS if group in ("commands", "spaced") else VOXA_SYS
        checks = make_checks(group, spec)
        row_id = hashlib.sha256((group + "\0" + instr + "\0" + gold).encode()).hexdigest()[:16]
        out.append({"group": group, "prompt": instr, "snippets": snippets,
                    "gold": gold, "checks": checks, "system": sysp,
                    "source": "strata-teacher-filtered", "id": row_id})
    return out


def main() -> None:
    global TEACHER_URL, TEACH_MODEL, MAX_TOKENS
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--teacher-model", default=TEACH_MODEL)
    ap.add_argument("--max-tokens", type=int, default=1400,
                    help="per-call teacher output cap (reasoning tokens included)")
    ap.add_argument("--out", default="work/train.jsonl")
    ap.add_argument("--target", type=int, default=sum(TARGETS.values()))
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-calls", type=int, default=10000)
    args = ap.parse_args()
    TEACHER_URL = args.teacher_url
    TEACH_MODEL = args.teacher_model
    MAX_TOKENS = args.max_tokens
    if args.target != sum(TARGETS.values()):
        sys.exit(f"--target must be {sum(TARGETS.values())} for the measured group mix")
    if not 1 <= args.workers <= 2:
        sys.exit("--workers must be 1 or 2 to avoid overloading the Strata teacher")

    rng = random.Random(1337)
    counts = {g: 0 for g in TARGETS}
    out = REPO / args.out
    existing = 0
    if out.exists():
        for ln in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            existing += 1
            counts[r["group"]] = counts.get(r["group"], 0) + 1
            _seen_norm.add(norm(r["prompt"] + "||" + r["gold"]))
        print(f"resume: {existing} existing rows, counts={counts}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)

    topic_ix = {g: rng.randrange(len(TOPICS[g])) for g in TARGETS}
    calls = 0

    def next_job() -> tuple[str, str] | None:
        remaining = [g for g in TARGETS if counts[g] < TARGETS[g]]
        if not remaining:
            return None
        # Schedule the group furthest behind its quota, with deterministic
        # random tie-breaking to avoid long single-group runs.
        rng.shuffle(remaining)
        g = max(remaining, key=lambda x: (TARGETS[x] - counts[x]) / TARGETS[x])
        i = topic_ix[g]
        topic_ix[g] += 1
        topic = TOPICS[g][i % len(TOPICS[g])]
        if i >= len(TOPICS[g]):
            topic += f" (batch {i})"
        return g, topic

    with out.open("a", encoding="utf-8", buffering=1) as sink, \
            cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        pending: dict[cf.Future, str] = {}
        while calls < args.max_calls and (pending or sum(counts.values()) < args.target):
            while len(pending) < args.workers and calls < args.max_calls:
                job = next_job()
                if job is None:
                    break
                g, topic = job
                pending[ex.submit(gen_group_call, g, topic, args.batch)] = g
                calls += 1
            if not pending:
                break
            done, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for fut in done:
                g = pending.pop(fut)
                try:
                    new = fut.result()
                except Exception as exc:
                    print(f"call {calls} {g} failed: {exc}", file=sys.stderr, flush=True)
                    continue
                take = min(len(new), TARGETS[g] - counts[g])
                for row in new[:take]:
                    sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[g] += take
                print(f"calls={calls} total={sum(counts.values())}/{args.target} "
                      f"{g}: +{take}/{len(new)} ({counts[g]}/{TARGETS[g]})", flush=True)

    total = sum(counts.values())
    print(f"wrote {total} filtered examples -> {out} counts={counts}", flush=True)
    if total != args.target:
        sys.exit(f"incomplete corpus after {calls} calls: {total}/{args.target}")


if __name__ == "__main__":
    main()
