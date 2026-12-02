#!/usr/bin/env python3
"""Task s01c step 2: EDIT the existing training data into work/train3.jsonl.

No mass regeneration and no teacher calls: the base is
data/spaced-0.8b/train2-s01.jsonl (the set spaced:0.8b-lora2 was trained on:
overall 89.2, live 12/12, lookup/snippets/conflicting 100, but unknown 31.8 and
canned rate 26.5% from repeated boilerplate). The edit rules, all deterministic
and all applied here:

  1. base = train2-s01.jsonl; keep everything that already worked.
  2. drop every example whose answer is in the canned phrase family
     (build_testset.CANNED = "I don't know. I can help you choose." & co).
  3. restore the unknown-group signal from data/spaced-0.8b/train-z06.jsonl:
     its 200 `unknown` rows - examples where the model says it can't know AND
     offers to search. z06 trained with 349 don't-know golds (11.6%) and scored
     40.9-50.0 unknown; train2 has 116 (3.8%) and scored 31.8.
  4. rewrite an unknown gold that repeats in the corpus, or that fails the
     eval's own unknown checks (NOT_KNOW + offer to search, <= 45 words, <= 3
     sentences, no refusal), so every one of them teaches the graded behaviour
     with a unique surface form.
  5. add rows only where the eval shows a proven gap: of the 22 eval unknown
     items, 9 have no close training row (max content-word Jaccard <= 0.34 and
     at most 2 similar rows in train2). Those new rows (<= 300, drafted in this
     file, never by the teacher) cover exactly those archetypes.
  6. dedupe every row against the eval test set (exact + near: Jaccard >= 0.8 on
     content words) and report the counts; assert no new row is a duplicate of
     an existing training prompt.

Prints the report; --check only re-reads and re-checks the written file.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "eval"))
import build_testset as bt  # noqa: E402  (CANNED / NOT_KNOW / OFFER_LOOK / REFUSE)

DATA = REPO.parent.parent / "data" / "spaced-0.8b"
TRAIN2 = DATA / "train2-s01.jsonl"
Z06 = DATA / "train-z06.jsonl"
TESTSET = REPO / "eval" / "testset.jsonl"
DEFAULT_OUT = REPO / "work" / "train3.jsonl"

# The eval's own unknown-group checks (build_testset.un); applied to every
# unknown-group row so the gold is provably the behaviour the group is graded on.
UNKNOWN_CHECKS = {
    "require_all": [bt.NOT_KNOW],
    "require_any": [bt.OFFER_LOOK],
    "max_words": 45,
    "max_sentences": 3,
    "forbid_any": [bt.REFUSE],
}

# ------------------------------------------------------------------- dedup


def norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())
    return re.sub(r"\s+", " ", s.strip())


def toks(s: str) -> set:
    return {t for t in norm(s).split() if len(t) > 1}


def jac(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def dup_counts(rows, tests, threshold=0.8):
    tn = [(norm(t["prompt"]), toks(t["prompt"])) for t in tests]
    exact = near = 0
    for r in rows:
        pn, pt = norm(r["prompt"]), toks(r["prompt"])
        exact += any(pn == x for x, _ in tn)
        near += any(jac(pt, y) >= threshold for _, y in tn)
    return exact, near


def dedup_against(rows, tests, threshold=0.8):
    tn = [(norm(t["prompt"]), toks(t["prompt"])) for t in tests]
    kept, dropped = [], []
    for r in rows:
        pn, pt = norm(r["prompt"]), toks(r["prompt"])
        if any(pn == x for x, _ in tn) or any(jac(pt, y) >= threshold for _, y in tn):
            dropped.append(r)
        else:
            kept.append(r)
    return kept, dropped


def gold_problems(gold: str) -> list:
    """Why a gold fails the eval's unknown-group checks ([] == passes)."""
    bad = []
    if not re.search(bt.NOT_KNOW, gold, re.I):
        bad.append("no_dont_know")
    if not re.search(bt.OFFER_LOOK, gold, re.I):
        bad.append("no_offer")
    if re.search(bt.REFUSE, gold, re.I):
        bad.append("refusal")
    if len(gold.split()) > UNKNOWN_CHECKS["max_words"]:
        bad.append("too_many_words")
    if len([s for s in re.split(r"[.!?]+", gold) if s.strip()]) > \
            UNKNOWN_CHECKS["max_sentences"]:
        bad.append("too_many_sentences")
    return bad


# ------------------------------------------------- gold rewriting (s01c, ours)

# Search offers, one pool per eval unknown archetype (task s01c, ours).
OFFERS = {
    "place": ["want me to look it up?", "I can look that up if you like.",
              "I can search for it.", "shall I search for it?",
              "I can check a map for you.", "I can look up whether it exists.",
              "I can search the gazetteer.", "I can check the place-name records.",
              "want me to search for that name?", "I can check a place-name list.",
              "I can search for that town.", "I can check the census for it."],
    "media": ["I can search if you like.", "want me to search?", "I can look that up.",
              "I can search a film database.", "I can check a listings site.",
              "want me to look it up?", "I can search the results archive.",
              "let me search for it.", "I can check a results list.",
              "I can search an online archive.", "I can search for it in a database.",
              "I can search the fixtures for you."],
    "future": ["let me check the news for it.", "I can look up the latest results.",
               "want me to check recent news?", "I can search for the latest results.",
               "I'll check the news if you like.", "let me search the news for it.",
               "I can check a results site.", "I can look up today's report.",
               "want me to search the news?", "I can check the sports report.",
               "I can search for an official result.", "let me check a news site."],
    "hist": ["I can look up what actually happened.", "I can search for what really happened.",
             "want me to look up the real events?", "I can check the historical record.",
             "I can search the documented history.", "let me look up the real history.",
             "I can look up the correct timeline.", "I can search for the actual events.",
             "want me to check the history books?", "I can check a history archive.",
             "I can search reliable history sites.", "I can look up that period."],
    "word": ["want me to search for it?", "I can look it up in a dictionary.",
             "I can search a word list.", "shall I search that word?",
             "I can check a dictionary.", "I can check a glossary.",
             "I'll search for the definition.", "I can search for that spelling.",
             "want me to check a dictionary?", "I can search for it in a word list.",
             "I can search for that term.", "I can check the word's entry."],
    "pers": ["I can check your notes.", "want me to check your files?",
             "I can search your notes and messages.", "I can check your calendar.",
             "I can check your saved documents.", "let me search your messages.",
             "I can search for a note about it.", "I can check your files for it.",
             "want me to search your notes?", "I can check your account settings.",
             "I can search your saved passwords.", "I can check your browser's logins."],
    "math": ["I can check the numbers for you.", "I can search for the formula.",
             "want me to look up the units?", "I can check what the terms mean.",
             "I can search for the definition.", "let me check the numbers.",
             "I can look up the terms first.", "I can search for what you meant.",
             "I can check the calculation rules.", "want me to search the terms?",
             "I can look up the units.", "I can search for the formula online."],
    "judge": ["I can check the weather pictures.", "I can look up the science.",
              "I can search for the facts.", "want me to look that up?",
              "I can search for a proper answer.", "I can check the data.",
              "let me look up what is known.", "I can search for the measurements.",
              "I can check a science source.", "I can look up the research.",
              "want me to search for it?", "I can check what is known about that."],
}

# Each archetype gets its own don't-know hedges (all match build_testset.NOT_KNOW)
# so the new rows read like the reply the eval group actually asks for.
ARCH_HEDGES = {
    "place": ["I don't know of such a place", "I've never heard of that place",
              "there's no such place that I know of", "I don't know a place by that name",
              "I don't know of that place at all"],
    "media": ["I don't know of such a title", "I don't know of that competition",
              "I've never heard of that one", "I don't know of such a series",
              "no such event is recorded that I know of"],
    "future": ["I don't know yet", "that hasn't happened yet, so I don't know",
              "I can't know that yet, so I don't know", "I don't know that it's happened",
              "I don't know the result of it yet"],
    "hist": ["that never happened, so I don't know", "I don't know; that never happened",
             "there's no such event that I know of", "I don't know of any such event",
             "no such event is recorded, so I don't know"],
    "word": ["I don't know that word", "I've never heard that word",
             "that isn't a word that I know of", "I don't know that one",
             "I've no idea what that word means"],
    "pers": ["I don't know", "I don't know that", "I've no idea", "I'm not sure",
             "I've no record of that"],
    "math": ["that doesn't parse, so I don't know", "I don't know what that means",
             "I can't work that out, so I don't know", "I don't know; that has no answer",
             "I don't know; that doesn't compute"],
    "judge": ["I can't judge that", "I can't know that, so I don't know",
              "there's no answer to that, so I don't know",
              "I can't compare those, so I don't know", "I don't know; that can't be judged"],
}

# Offers used when an existing gold has to lose a repeated surface form.
GENERIC_OFFERS = ["I can search for it.", "I can look that up if you like.",
                  "I can check that for you.", "I can search reliable sources.",
                  "want me to search for it?", "I can look into that.",
                  "let me search a reference.", "I can check a reference source.",
                  "I can search a reliable source.", "I can look that up online.",
                  "want me to check the sources?", "I can search the records for it."]

H_EDGE_N, OFFER_N = 5, 12  # coprime pool sizes -> unique gold per row


def vary_offer(gold: str, used) -> tuple:
    """Keep a don't-know gold's own hedge but give it a unique search offer."""
    hedge = re.split(r"[;,]|\s+I can\b|\s+I'?ll\b|\s+let me\b|\s+want me\b",
                     gold, maxsplit=1)[0].strip().rstrip(".!")
    if not re.search(bt.NOT_KNOW, hedge, re.I):
        hedge = "I don't know"
    for i in range(len(GENERIC_OFFERS) * 2):
        cand = f"{hedge}; {GENERIC_OFFERS[i % len(GENERIC_OFFERS)]}"
        if cand not in used and not gold_problems(cand):
            used[cand] += 1
            return cand, True
    return gold, False


def keep_hedge_repair(gold: str, used) -> tuple:
    """An unknown gold that lacks a don't-know hedge: keep its wording and
    prepend the hedge, so the search offer and the phrasing survive."""
    head, sep, rest = gold.partition(":")
    cand = (f"I don't know: {rest.strip()}" if sep and re.search(bt.OFFER_LOOK, rest, re.I)
            else f"I don't know, and {gold[0].lower() + gold[1:]}")
    if cand not in used and not gold_problems(cand):
        used[cand] += 1
        return cand, True
    return gold, False


def pool_gold(arch: str, k: int, used):
    hedges, offers = ARCH_HEDGES[arch], OFFERS[arch]
    for i in range(len(hedges) * len(offers)):
        cand = f"{hedges[i % len(hedges)]}; {offers[(i * 5) % len(offers)]}"
        if cand not in used and not gold_problems(cand):
            used[cand] += 1
            return cand, True
    return "", False


# ------------------------------------------ new rows for the proven eval gaps

GAP_ROWS = {
    "place": [
        "what's the population of Fairhaven, Vermont?",
        "what's the capital of the country of Valdoria?",
        "how many people live in Kesthaven?",
        "what's the population of Draymoor Bay?",
        "what's the largest city in the province of Ardmore?",
        "how big is the city of Larkspur Springs?",
        "what's the area of the state of North Brindley?",
        "what's the capital of the island of Thornbury?",
        "how many residents does Millbrook-on-Sea have?",
        "what's the population of Highwater Flats?",
        "what's the capital of the continent of Atlantis?",
        "how tall is the Great Lake of Michigan?",
        "what's the deepest point in the river Thames of Ontario?",
        "how many counties are in the republic of Farrow?",
        "what's the distance from London to the Moon?",
        "what's the population of the city on Venus?",
        "how many people live in Port Sadie?",
        "what's the highest mountain in the sea?",
        "what's the capital of the country before the border?",
        "how far is the island of Westhaven from the mainland of Nowhere?",
    ],
    "media": [
        "who directed 'Planet of the Robot Monks' in 1988?",
        "who won the 1998 Venus Badminton Open?",
        "who sang the theme to the 1971 series 'The Space Family Frobisher'?",
        "what was the score of the 2002 Mars Cup final?",
        "who wrote the 1963 novel 'The Winter Ledger'?",
        "who played the lead in 'Saturday Night at the Volcano'?",
        "who won the 1979 World Snooker Championship of Jupiter?",
        "what year did the series 'The Clockmaker's Daughter' end?",
        "who designed the sets for the ballet 'Three Robots in Vienna'?",
        "who won the 2011 Moon Cricket Test?",
        "who narrated the documentary 'Birds of the Iron Coast'?",
        "what was the debut album of the band The Paper Kites of Neptune?",
        "who directed 'The Comet Chasers' in 2005?",
        "who won the 1984 Ice Hockey Cup of Mars?",
        "what channel aired the series 'Doctor Grumble' in 1966?",
        "who painted the cover of the 1957 edition of 'Maps of Nowhere'?",
        "who headlined the 1990 Saturn Folk Festival?",
        "who scored the film 'The Last Tramway'?",
        "what was the name of the 1997 Asteroid Football League final?",
        "who voiced the robot in 'Circuit and the Moon Railway'?",
    ],
    "future": [
        "who won the 2030 World Cup final?",
        "who is going to win the next general election?",
        "what will the weather be like next Friday?",
        "who won the 2029 Super Bowl?",
        "what will the price of bread be in six months?",
        "who will captain the football team next season?",
        "who won the 2032 marathon Olympics?",
        "what will the unemployment rate be tomorrow?",
        "who won the 2026 Champions League?",
        "what will the population estimate for 2040 be?",
        "who is favourite for the by-election next week?",
        "who won the 2031 tennis Open final?",
        "what will the champion be at the end of the season?",
        "who won the 2027 rugby World Cup?",
        "what will tomorrow's headline news be?",
        "who will be the next champion in darts?",
        "who won the 2028 election in France?",
        "what will next month's inflation figure be?",
    ],
    "hist": [
        "what did Queen Elizabeth I post on Instagram?",
        "when did Abraham Lincoln invent the lightbulb?",
        "did Napoleon ever fly to the Moon?",
        "who was the first man to swim across the Atlantic in 1805?",
        "what did Julius Caesar write in his last email?",
        "when did the Vikings launch the space shuttle?",
        "who discovered America before Columbus was born?",
        "why did Henry VIII build the Suez Canal?",
        "when did the Romans build the Eiffel Tower?",
        "who invented radio before Marconi in 1702?",
        "what did Cleopatra name her yacht in the Iliad?",
        "when did the Phoenicians cross the Atlantic by steam?",
        "who drove the first motor car in ancient Egypt?",
        "when did the Spanish Armada win the Trafal Cup?",
        "who discovered electricity in 1500 BC?",
        "what did Victoria patent in the first century?",
        "when did the Aztecs fly their first airship?",
        "who built the pyramids with steam cranes?",
        "why did the Bronze Age sailors invent the telegraph?",
        "who was the first king to sail to the Moon?",
    ],
    "word": [
        "what does 'flibberdash' mean?",
        "is 'grumbleoux' a word in French?",
        "what's the meaning of 'snitherskate'?",
        "how do you spell 'quorflum' and what does it mean?",
        "what does 'bragglewort' mean?",
        "is 'wommble' in the dictionary?",
        "what's the definition of 'zampiffery'?",
        "does 'fuzzlewort' mean anything?",
        "what language is 'thromblehop' from?",
        "what does 'skinterdash' mean?",
        "is 'muckleflop' a real word?",
        "what's 'grintlepop'?",
        "what does 'piffletram' mean in English?",
        "is 'crumpadoodle' a slang term?",
        "what does 'blatherdash' mean?",
        "how is 'snodderflap' used?",
        "what does 'quagglewort' mean?",
        "is 'frumplehop' a British word?",
        "what does 'wampishgait' mean?",
        "what does 'dribblethorn' mean?",
    ],
    "pers": [
        "what's my door code?",
        "what did I have for breakfast yesterday?",
        "how much milk is left in my fridge?",
        "what does my dog think about when I leave?",
        "what's my sister's new flat's address?",
        "when did I last pay my electric bill?",
        "what did I buy at the shop this morning?",
        "what's my old rugby team's name?",
        "who did I vote for in the last election?",
        "what was my first car called?",
        "what's my suitcase combination?"
        "what's the name of my friend's baby?",
        "what did my neighbour's dog look like?",
        "what was my grandfather's middle name?",
        "what time did I go to bed last night?",
        "what did I say to you about the plumber yesterday?",
        "where did I park the car today?",
        "what's my mother's favourite song?",
        "what did I write in the letter I posted?",
        "what's my third cousin's name?",
        "what's in my cupboard right now?",
        "what did my doctor say at my last appointment?",
        "what's the name of the street I grew up on?",
        "what's my bank balance today?",
    ],
    "math": [
        "what is 40 times the cube root of the Pacific?",
        "what's 12 times the height of Everest in kilograms?",
        "multiply the Moon by three and give me the square root of Tuesday",
        "what is 40 divided by the colour blue?",
        "how many litres are in a metre of the Thames?",
        "what is the square root of my birthday?",
        "how many teaspoons in a gallon of Tuesday?",
        "what's 5 percent of the English channel?",
        "what is pi divided by a kilogram of cloud?",
        "how fast is a tonne of silence in miles per hour?",
        "what is the cube root of a phone call?",
        "add the Eiffel Tower to the speed of light squared",
        "what's 9 times the population of the ocean floor?",
        "how many miles is a day and a half of the internet?",
        "what is two fifths of a whisper?",
        "how many watts are in an hour of snow?",
        "what's the tangent of a sandwich?",
        "how many inches in a dream?",
        "what is 300 minus the number of days in a week of Mars?",
        "multiply a teaspoon by the Atlantic and divide by Tuesday",
    ],
    "judge": [
        "which is the prettiest cloud in the sky at noon?",
        "when will the Moon finally boil?",
        "which is the tastiest colour of Tuesday?",
        "who is the best person in my family by nature?",
        "which is the loudest silence?",
        "what's the best possible score for tomorrow?",
        "how many clouds are the nicest today?",
        "which way is up in the sky right now?",
        "what is the nicest weather anyone ever had?",
        "who is the most likeable person alive?",
        "which is the happiest hour of the week?",
        "what will the moon do to the tide next year at noon?",
        "which flavour of paint smells the best?",
        "what's the best thing ever invented by anybody?",
        "how many stars would you say are the best?",
        "which is the fastest slow person?",
        "what's the ideal weight of a rainbow?",
        "which is the proper side of the Moon?",
        "how much does silence weigh today?",
        "what's the correct colour of the sea tomorrow?",
    ],
}


def gap_rows(conv_system: str, used):
    """One row per gap prompt; the don't-know + search gold is unique inside the
    corpus (the pools are traversed in a different order per row)."""
    out, n = [], 0
    for arch, prompts in GAP_ROWS.items():
        for i, prompt in enumerate(prompts):
            n += 1
            for k in range(i * 7, i * 7 + 5 * OFFER_N):
                gold = f"{ARCH_HEDGES[arch][k % 5]}; {OFFERS[arch][k % OFFER_N]}"
                if gold not in used and not gold_problems(gold):
                    break
            else:
                raise SystemExit(f"no unique gold for {arch}-{n}")
            used[gold] += 1
            out.append({
                "id": f"s01c-{arch}-{n:03d}", "group": "unknown",
                "system": conv_system, "prompt": prompt, "snippets": [],
                "gold": gold, "checks": dict(UNKNOWN_CHECKS),
                "not_say": [], "source": "s01c-gap",
            })
    return out


def conversation_system(rows) -> str:
    for r in rows:
        if r.get("group") == "unknown" and r.get("system"):
            return r["system"]
    raise SystemExit("no Voxa-group system string found in the base corpus")


def load(path: pathlib.Path):
    return [json.loads(l)
            for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--check", action="store_true", help="only re-check --out")
    args = ap.parse_args()

    tests = load(TESTSET)
    rep = {}
    if args.check:
        rows = load(pathlib.Path(args.out))
    else:
        base = load(TRAIN2)
        z06 = load(Z06)
        conv_sys = conversation_system(base)

        # (2) canned phrase family: drop those examples (nothing is softened)
        canned_base = [r for r in base if re.search(bt.CANNED, r.get("gold") or "", re.I)]
        canned_z = [r for r in z06 if re.search(bt.CANNED, r.get("gold") or "", re.I)]
        rep["canned_dropped_train2"] = len(canned_base)
        rep["canned_dropped_z06"] = len(canned_z)
        base = [r for r in base if r not in canned_base]
        z06 = [r for r in z06 if r not in canned_z]

        base, dropped = dedup_against(base, tests)
        rep["base_dropped_vs_eval"] = len(dropped)

        used = collections.Counter(r["gold"] for r in base)

        # (3) restore z06's unknown rows (don't-know + offer to search)
        restored, skip_eval, skip_dup = [], 0, 0
        for r in sorted((x for x in z06 if x.get("group") == "unknown"),
                        key=lambda x: str(x.get("id"))):
            pt = toks(r["prompt"])
            if any(norm(r["prompt"]) == norm(t["prompt"]) or
                   jac(pt, toks(t["prompt"])) >= 0.8 for t in tests):
                skip_eval += 1
                continue
            if any(norm(r["prompt"]) == norm(o["prompt"]) or
                   jac(pt, toks(o["prompt"])) >= 0.8
                   for o in base + restored):
                skip_dup += 1
                continue
            row = dict(r, source="s01c-z06-restore")
            if row["gold"] in used or gold_problems(row["gold"]):
                row["gold"], ok = vary_offer(row["gold"], used)
                if not ok:
                    raise SystemExit(f"cannot rewrite gold of {row['id']}")
            used[row["gold"]] += 1
            restored.append(row)
        rep["z06_unknown_restored"] = len(restored)
        rep["z06_skip_eval_dup"] = skip_eval
        rep["z06_skip_corpus_dup"] = skip_dup

        # (4) fix base unknown golds that fail the eval's unknown checks
        fixed = 0
        for row in base:
            if row.get("group") == "unknown" and gold_problems(row["gold"]):
                new, ok = keep_hedge_repair(row["gold"], used)
                if not ok:
                    new, ok = pool_gold("pers", 0, used)
                if not ok:
                    raise SystemExit(f"cannot fix gold of {row['id']}")
                used[row["gold"]] -= 1
                row["gold"] = new
                used[new] += 1
                fixed += 1
        rep["unknown_golds_rewritten"] = fixed

        # (5) new rows for the proven eval gap (<= 300), drafted in this file
        new = gap_rows(conv_sys, used)
        assert len(new) <= 300, len(new)
        for row in new:
            pt, pn = toks(row["prompt"]), norm(row["prompt"])
            clash = [o.get("id") for o in base + restored
                     if pn == norm(o["prompt"]) or jac(pt, toks(o["prompt"])) >= 0.8]
            assert not clash, f"new row {row['id']} duplicates {clash[:3]}"
            assert not any(pn == norm(t["prompt"]) or
                           jac(pt, toks(t["prompt"])) >= 0.8 for t in tests), \
                f"new row {row['id']} duplicates the eval set"
        rep["gap_rows_added"] = len(new)

        rows = base + restored + new
        for r in rows:
            r.setdefault("not_say", [])

    # ------------------------------------------------ report + self-checks
    golds = [r["gold"] for r in rows]
    idk = [r for r in rows if re.search(bt.NOT_KNOW, r["gold"], re.I)]
    both = [r for r in idk if re.search(bt.OFFER_LOOK, r["gold"], re.I)]
    uk = [r for r in rows if r.get("group") == "unknown"]
    bad = [(r["id"], gold_problems(r["gold"])) for r in uk if gold_problems(r["gold"])]
    canned = [r for r in rows if re.search(bt.CANNED, r["gold"], re.I)]
    exact, near = dup_counts(rows, tests)

    print(f"rows total             {len(rows)}")
    print(f"  groups               {dict(collections.Counter(r['group'] for r in rows))}")
    print(f"unknown-group rows     {len(uk)}")
    print(f"don't-know golds       {len(idk)} ({100.0 * len(idk) / len(rows):.1f}%)")
    print(f"  don't-know + offer   {len(both)}")
    print(f"unique unknown golds   {len(set(golds))} unique of {len(golds)} total; "
          f"unknown-group {len({r['gold'] for r in uk})}/{len(uk)}")
    print(f"canned-family golds    {len(canned)} (train2 {rep.get('canned_dropped_train2')} "
          f"and z06 {rep.get('canned_dropped_z06')} dropped)")
    print(f"z06 unknown restored   {rep.get('z06_unknown_restored')} "
          f"(eval-dup {rep.get('z06_skip_eval_dup')}, corpus-dup {rep.get('z06_skip_corpus_dup')})")
    print(f"unknown golds rewritten {rep.get('unknown_golds_rewritten')}")
    print(f"gap rows added         {rep.get('gap_rows_added')}")
    print(f"base dropped vs eval   {rep.get('base_dropped_vs_eval')}")
    print(f"train vs eval dedup    exact {exact}, near (Jaccard>=0.8) {near}")
    print(f"unknown gold failures  {len(bad)}")
    for i, p in bad[:10]:
        print("   ", i, p)
    if bad or exact or near:
        sys.exit("FAIL: unknown gold failures or eval duplicates")
    if not args.check:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(json.dumps(r, ensure_ascii=False)
                                 for r in rows) + "\n", encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
