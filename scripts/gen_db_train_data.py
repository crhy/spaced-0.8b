#!/usr/bin/env python3
"""Task s03 step 2: build the LMLM db-query training corpus and eval questions.

Three deterministic outputs (seed 1337, no teacher calls):

  work/facts.db                 the gold factbase: tests/factbase/gold/*.txt +
                                data/facts/spaced-12.26.md ingested with the rule
                                extractor (single-valued conflicts replace, later
                                file wins; negations delete).
  work/train-db.jsonl           replay rows from work/train3.jsonl (kept unless
                                they would teach a stored fact from memory) +
                                db-query rows (query span + MASKED value) +
                                db-neg chit-chat rows (no lookup).
  work/db_eval_questions.jsonl  one held-out-phrasing question per
                                (entity, relation) with its expected values.

The VALUE in a db-query gold carries "value"/"value_span", so scripts/train_lora.py
masks those tokens out of the loss (-100): the model only ever learns to emit the
span, the fact lives in facts.db, not the weights (docs/factbase-research.md).
Deleting a row therefore really forgets it - the model still asks, the lookup
comes back empty, and the answer is "I don't have that stored."

Db rows use the release Modelfile SYSTEM + DB_RULE (factbase.generate), the exact
prompt the model file serves at inference, so train and deployment agree.

Usage:
  work/venv/bin/python scripts/gen_db_train_data.py \
      --db work/facts.db --out work/train-db.jsonl \
      --eval-out work/db_eval_questions.jsonl --replay work/train3.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from factbase.db import FactDB                      # noqa: E402
from factbase.ingest import Ingester                # noqa: E402
from factbase.query import ask                      # noqa: E402
from factbase.schema import Schema                  # noqa: E402
from factbase.generate import DB_RULE, with_db_rule  # noqa: E402

SEED = 1337
GOLD_DIR = REPO / "tests" / "factbase" / "gold"
RELEASE_FACTS = REPO / "data" / "facts" / "spaced-12.26.md"
MODFILE = REPO / "work" / "Modelfile.lora.fromhistory"

# Question phrasings per relation. TRAIN_Q are the training surface forms (the
# model learns question -> span); EVAL_Q is one held-out form per relation, so
# the lookup rate measures generalisation, not memorisation. {e} = display name.
TRAIN_Q = {
    "born_in": ["Where was {e} born?", "What is {e}'s birthplace?", "Where is {e} from?"],
    "lives_in": ["Where does {e} live?", "Where does {e} live now?", "Which city does {e} live in?"],
    "works_at": ["Where does {e} work?", "Who does {e} work for?", "What company does {e} work at?"],
    "likes": ["What does {e} like?", "What is {e} fond of?", "What is {e} into?"],
    "prefers": ["What does {e} prefer?", "What is {e}'s favourite?", "Which does {e} prefer most?"],
    "uses": ["What does {e} use?", "What does {e} use these days?", "Which tool does {e} use?"],
    "knows": ["What does {e} know?", "What is {e} knowledgeable about?", "What topics does {e} know?"],
    "capital_of": ["What is the capital of {e}?", "What is {e}'s capital city?", "Which city is the capital of {e}?"],
    "based_on": ["Where is {e} based?", "Where is {e}'s headquarters?", "In which city is {e} headquartered?"],
    "nationality": ["What is {e}'s nationality?", "What nationality does {e} have?", "What country is {e} a national of?"],
}
EVAL_Q = {
    "born_in": "Where is {e}'s hometown?",
    "lives_in": "Where does {e} reside?",
    "works_at": "What is {e}'s job?",
    "likes": "What does {e} enjoy?",
    "prefers": "What does {e} like best?",
    "uses": "What does {e} use for their work?",
    "knows": "What does {e} know about?",
    "capital_of": "What city serves as the capital of {e}?",
    "based_on": "Which city hosts {e}'s headquarters?",
    "nationality": "What citizenship does {e} hold?",
}

# Chit-chat negatives: no factbase lookup, no span. (task step 2 negatives.)
NEGATIVES = [
    ("Hello!", "Hello! What can I do for you?"),
    ("Hi there.", "Hi! How can I help?"),
    ("Hey.", "Hey! What's up?"),
    ("Thanks a lot.", "You're welcome!"),
    ("Thank you so much.", "Anytime! Happy to help."),
    ("Thanks, that helps.", "Glad I could help!"),
    ("Good morning.", "Good morning! What's on your mind?"),
    ("Good evening.", "Good evening! How was your day?"),
    ("Goodbye for now.", "Bye! Talk soon."),
    ("See you later.", "See you! Have a good one."),
    ("That's funny.", "Glad you liked it!"),
    ("Haha, nice one.", "Glad that made you smile!"),
    ("Tell me a joke.", "Why did the developer go broke? He used up all his cache."),
    ("Another joke, please.", "I told my computer I needed a break, so it went to sleep."),
    ("What's your name?", "I'm Voxa, your assistant on this computer."),
    ("Who are you?", "I'm Voxa, your voice assistant."),
    ("What can you do?", "I can open your apps, find files, and answer questions."),
    ("Are you there?", "I'm here! What do you need?"),
    ("That's nice.", "Thanks! Anything else on your mind?"),
    ("Cool.", "Glad you think so!"),
    ("Ok, got it.", "Great! Let me know if you need anything."),
    ("Sounds good.", "Perfect! Talk soon."),
    ("No worries.", "All good!"),
    ("That's okay.", "No problem at all!"),
    ("Help me relax.", "Want me to play some music?"),
    ("I'm bored.", "Want me to find something fun to do?"),
    ("It's getting dark.", "Shall I turn on the lights?"),
    ("What's the weather like outside?", "I can't see outside, but I can look up the forecast."),
    ("Do you like music?", "I enjoy a good playlist. What are you into?"),
    ("Sing something.", "I'll leave the singing to you!"),
    ("What do you think?", "I think you should do what feels right."),
    ("Are you friendly?", "Always! How can I help today?"),
    ("Good job.", "Thanks! I try my best."),
    ("You're helpful.", "That's kind of you! Anything else?"),
    ("Nice work.", "Thanks! Happy to help."),
    ("Let's chat.", "Sure! What's on your mind?"),
    ("Keep me company.", "I'm here with you! What shall we do?"),
    ("I'm tired.", "Want me to play something calming?"),
    ("It's late.", "Maybe it's time to wind down. Want a reminder?"),
    ("That's enough.", "Alright! I'm here if you need me."),
]


def release_system() -> str:
    """The stage-0 SYSTEM text from the release Modelfile (what the model file serves)."""
    line = None
    for ln in MODFILE.read_text(encoding="utf-8").splitlines():
        if ln.startswith('SYSTEM "'):
            line = ln[len('SYSTEM "'):]
            break
    if line is None:
        sys.exit(f"FATAL: no SYSTEM line in {MODFILE}")
    return line.rstrip('"').replace("\\n", "\n")


def display(key: str) -> str:
    """Natural spoken form of an entity key: 'marie curie' -> 'Marie Curie'."""
    return " ".join(w[:1].upper() + w[1:] for w in key.split())


def build_db(path: pathlib.Path) -> tuple[FactDB, list]:
    """Ingest the gold docs + release facts into a fresh DB; return (db, log)."""
    if path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = FactDB(path)
    ing = Ingester(db, Schema(), use_llm=False)
    log: list = []
    for f in sorted(GOLD_DIR.glob("*.txt")):
        log.extend(ing.ingest_file(f))
    log.extend(ing.ingest_file(RELEASE_FACTS))
    return db, log


def span_gold(entity_key: str, relation: str, value: str) -> tuple[str, list[int]]:
    """Query-span gold + the value's exact char span inside it."""
    span = f"<|db_retrieve|>{entity_key}|{relation}<|/db|>"
    gold = f"{span} {value}."
    start = len(span) + 1
    return gold, [start, start + len(value)]


def drops_from_db(db: FactDB, schema: Schema, row: dict) -> bool:
    """True when a replay row would teach a stored fact from memory.

    The row's prompt must resolve to a factbase entity (ask) AND its gold must
    contain one of that entity's stored values (word-boundary). Chit-chat,
    identity and command rows that merely mention a name stay: their prompt does
    not resolve to a fact, so nothing is masked out of the replay by accident.
    """
    ans = ask(db, schema, row["prompt"])
    if not ans or not ans.rows:
        return False
    gold = row["gold"].lower()
    for r in ans.rows:
        v = r["value"].lower()
        if re.search(rf"(?<!\w){re.escape(v)}(?!\w)", gold):
            return True
    return False


def make_row(group: str, system: str, prompt: str, gold: str,
             value: str | None = None, value_span: list[int] | None = None) -> dict:
    row = {"group": group, "system": system, "prompt": prompt, "snippets": [],
           "gold": gold, "source": "s03-gen"}
    if value is not None:
        row["value"] = value
        row["value_span"] = value_span
    row["id"] = hashlib.sha256((group + "\0" + prompt + "\0" + gold).encode()).hexdigest()[:16]
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="work/facts.db")
    ap.add_argument("--out", default="work/train-db.jsonl")
    ap.add_argument("--eval-out", default="work/db_eval_questions.jsonl")
    ap.add_argument("--replay", default="work/train3.jsonl")
    args = ap.parse_args()

    db_path = REPO / args.db
    out_path = REPO / args.out
    eval_path = REPO / args.eval_out
    replay_path = REPO / args.replay
    rng = random.Random(SEED)

    db, log = build_db(db_path)
    schema = Schema()
    facts = db.all_facts()
    print(f"db: {len(facts)} rows, {len(db.entity_names())} entities, "
          f"{len(log)} conflict/negation events", flush=True)

    system = with_db_rule(release_system())

    # -- db-query rows: one row per unique (entity_key, relation), every training
    # phrasing for that relation; the value is the first stored value (masked).
    by_pair: dict[tuple[str, str], list] = {}
    for r in facts:
        by_pair.setdefault((r["entity_key"], r["relation"]), []).append(r)
    db_rows = []
    for (key, rel), rows in sorted(by_pair.items()):
        value = sorted(r["value"] for r in rows)[0]
        disp = display(key)
        for tmpl in TRAIN_Q.get(rel, []):
            gold, vspan = span_gold(key, rel, value)
            db_rows.append(make_row("db-query", system, tmpl.format(e=disp),
                                    gold, value=value, value_span=vspan))
    rng.shuffle(db_rows)

    # -- db-neg chit-chat rows (no lookup, no span).
    neg_rows = [make_row("db-neg", system, p, g) for p, g in NEGATIVES]

    # -- replay rows from train3.jsonl, conflict-filtered.
    replay = [json.loads(l) for l in replay_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    kept, dropped = [], []
    for r in replay:
        if drops_from_db(db, schema, r):
            dropped.append(r)
        else:
            kept.append(r)
    print(f"replay: {len(kept)} kept, {len(dropped)} dropped (would teach a stored "
          f"fact from memory)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        for r in db_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        for r in neg_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # -- eval questions: one held-out phrasing per (entity, relation).
    eval_items = []
    for (key, rel), rows in sorted(by_pair.items()):
        values = sorted({r["value"] for r in rows})
        eval_items.append({
            "id": hashlib.sha256((key + "\0" + rel).encode()).hexdigest()[:16],
            "entity_key": key, "display": display(key), "relation": rel,
            "values": values, "single": schema.is_single(rel),
            "question": EVAL_Q[rel].format(e=display(key)),
        })
    eval_path.write_text(
        "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in eval_items),
        encoding="utf-8")

    counts: dict[str, int] = {}
    for r in kept + db_rows + neg_rows:
        counts[r["group"]] = counts.get(r["group"], 0) + 1
    print(f"wrote {out_path}: {len(kept) + len(db_rows) + len(neg_rows)} rows "
          f"(replay {len(kept)}, db-query {len(db_rows)}, db-neg {len(neg_rows)})",
          flush=True)
    print(f"group counts: {counts}", flush=True)
    print(f"wrote {eval_path}: {len(eval_items)} eval questions "
          f"({sum(1 for it in eval_items if it['single'])} single-valued)", flush=True)
    db.close()


if __name__ == "__main__":
    main()