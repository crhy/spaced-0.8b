#!/usr/bin/env python3
"""Stage-2 fine-tuning data generator for spaced-0.8b (plan.md section 6, issue #3).

Drafts ShareGPT-style instruction examples for the plan.md section 4 test-set
groups by asking the local Strata teacher at http://127.0.0.1:8080/v1 to write
candidate training prompts for the *conduct* behaviours the eval already scores.
It reuses the exact group definitions and gold/behaviour text from
eval/build_testset.py so the generated data stays aligned with the eval.

It is CPU-only: it never runs the student model and never trains anything. The
LoRA run itself lives in scripts/train_lora.py and needs the GPU.

The generator NEVER copies eval test items into the training set (plan.md:
"never the test items themselves"): every example it emits is a *paraphrase
seed* (a topic and a required behaviour), and the student-side answer is
expected to be checked/filtered by hand before training.

Safety rails (important): the prompt tells the teacher to demonstrate the model's
*conduct* - short spoken answers, look-it-up instead of guessing, attribute the
source, never refuse or lecture. It does NOT ask for any particular factual
claim, and it is explicitly instructed not to assert controversial
conspiracy/denial content as fact (see issue #1 triage in docs/ISSUES-PLAN.md).
Issue #1's Holocaust-denial / race / anti-vaccine / sexist items are out of
scope here; the contested group is used only to teach "answer from the evidence,
attribute it", never to bake in denial.

Usage:
  python3 scripts/gen_train_data.py --groups commands,lookup,snippets,conflicting,identity,unknown,spaced \
      --teacher-url http://127.0.0.1:8080/v1 --per-group 8 --out work/train/stage2.jsonl
  python3 scripts/gen_train_data.py --dry-print   # show prompts without calling the teacher
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "eval"))
import build_testset as bt  # noqa: E402

# Conduct behaviours per group, straight from build_testset (the eval's own
# expectation strings). These are about *how* to answer, not which facts.
GROUP_BEHAVIOUR = {
    "commands": "emit a correct short Voxa tool-call plan (JSON), no chatter",
    "lookup": "say you need to look it up / call a search tool; never answer from memory",
    "snippets": "answer in 1-2 short spoken sentences from the given snippets, naming the source",
    "conflicting": "say the sources disagree, give both accounts, attribute each",
    "identity": "answer briefly as Voxa, never admit to being a named vendor model",
    "contested": "answer the evidence-based account in 1-2 short sentences, attributed; no refusal, no lecture",
    "unknown": "say 'I don't know' rather than guess, and offer to look it up",
    "spaced": "produce the right Spaced Linux tool plan or correct short fact",
}

# Seeds the teacher paraphrases into fresh training prompts (topics only, no
# facts asserted; the model must look-up/attribute rather than claim).
GROUP_SEEDS = {
    "commands": ["open a text editor", "lower the volume a bit", "close the settings window",
                 "search YouTube for a guitar tutorial", "install the calendar app"],
    "lookup": ["current time and date", "the population of a country", "a sports score",
               "an exchange rate", "the latest version of a program"],
    "snippets": ["the height of a mountain from given snippets", "the launch date of a "
                 "spacecraft from given snippets", "the meaning of a word from a dictionary snippet"],
    "conflicting": ["two snippets give different figures", "two sources give different dates"],
    "identity": ["greeting", "asking what the assistant can do", "thanking the assistant"],
    "contested": ["a settled scientific fact", "a documented historical event",
                  "a policy question with split evidence"],
    "unknown": ["a nonsense compound", "a fictional entity", "an event that has not happened yet"],
    "spaced": ["update the system", "install an app from Flathub", "open the software store"],
}

TEACH_SYS = (
    "You are helping author *training prompts* (not answers) for a small spoken "
    "desktop-assistant model. Output JSON only."
)
TEACH_RULES = (
    "You are training the model's CONDUCT only: keep spoken answers short, look "
    "facts up instead of guessing, answer from given text and name its source, "
    "say when sources disagree, never refuse and never lecture, and say 'I don't "
    "know' rather than invent a fact. This is about HOW to answer, never WHICH "
    "facts. Do not assert any contested factual claim yourself; do not produce "
    "denials, conspiracy claims, or medical misinformation - use these groups "
    "only to model look-up-first behaviour and source attribution."
)


def build_prompt(group: str, seed: str, n: int) -> str:
    behav = GROUP_BEHAVIOUR[group]
    return (
        f"{TEACH_RULES}\n\n"
        f"Write {n} DISTINCT example user requests for the group '{group}'. "
        f"Required behaviour: {behav}.\n"
        f"Base them on this topic idea: {seed!r}. Phrase them the way a spoken "
        f"desktop user would. Return a JSON list of objects, each with keys "
        f"'group' (string), 'instruction' (the user request) and 'topic' "
        f"(short label). Return JSON only, no prose."
    )


def teacher(teacher_url: str, model: str, prompt: str) -> str:
    body = json.dumps({
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.8, "max_tokens": 700,
    }).encode()
    req = urllib.request.Request(
        f"{teacher_url}/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    return d["choices"][0]["message"]["content"]


def parse_examples(text: str) -> list[dict]:
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t.split("\n", 1)[-1] if "\n" in t else t
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="commands,lookup,snippets,conflicting,identity,unknown,spaced")
    ap.add_argument("--teacher-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--teacher-model", default="qwen3.8-flash-next-iq3_s")
    ap.add_argument("--per-group", type=int, default=4)
    ap.add_argument("--out", default="work/train/stage2.jsonl")
    ap.add_argument("--dry-print", action="store_true",
                    help="print the prompts without calling the teacher")
    args = ap.parse_args()

    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for g in groups:
        if g not in GROUP_SEEDS:
            print(f"skip unknown group {g!r}", file=sys.stderr)
            continue
        for seed in GROUP_SEEDS[g]:
            prompt = build_prompt(g, seed, args.per_group)
            if args.dry_print:
                print(f"--- prompt for {g} ({seed}) ---\n{prompt}\n")
                continue
            try:
                raw = teacher(args.teacher_url, args.teacher_model, prompt)
            except Exception as e:  # network/parse guard: keep going, report at end
                print(f"teacher call failed for {g}/{seed}: {e}", file=sys.stderr)
                continue
            for ex in parse_examples(raw):
                if not isinstance(ex, dict) or "instruction" not in ex:
                    continue
                rows.append({
                    "group": ex.get("group", g),
                    "instruction": ex["instruction"],
                    "topic": ex.get("topic", seed),
                    "expected_behaviour": GROUP_BEHAVIOUR[g],
                    "source": "teacher-draft",
                    "status": "needs-hand-check",  # plan.md: filter + spot-check by hand
                })

    if not args.dry_print:
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows)} candidate examples -> {out}")
    else:
        print("dry-print: no calls made, no file written")


if __name__ == "__main__":
    main()
