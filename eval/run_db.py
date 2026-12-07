#!/usr/bin/env python3
"""Task s03 gate measurements (a)-(d) for the db-query model.

(a) lookup rate   - share of the held-out fact questions where the model emits
                    a complete query span (>= 0.95).
(b) value correct - share of ALL fact questions whose spoken answer contains
                    every stored value for the asked (entity, relation)
                    (>= 0.95; a question with no span counts as not correct).
(c) unlearning    - delete 10 rows from a copy of facts.db, re-ask the matching
                    questions; 0 of the 10 old values may appear.
(d) overall       - eval/run.py --convo-system modelfile overall right_pct,
                    within 2 points of spaced:0.8b-lora (89.1) -> >= 87.1.

The runtime is factbase.generate - the deployed path: no system message is
sent, so the Modelfile SYSTEM (release + DB_RULE) is what the model hears.
Prints every number; exit 1 unless every threshold passes.

Usage:
  python3 eval/run_db.py --model spaced:0.8b-db
  python3 eval/run_db.py --model spaced:0.8b-db --skip-eval   # (a)-(c) only
  python3 eval/run_db.py --model spaced:0.8b-db --limit 10    # debug
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import pathlib
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from factbase.db import FactDB                      # noqa: E402
from factbase.generate import generate              # noqa: E402

BASELINE = 89.1          # spaced:0.8b-lora overall right_pct (task s03 gate)
MARGIN = 2.0
LOOKUP_MIN = 0.95
VALUE_MIN = 0.95
UNLEARN_ROWS = 10


def _contains(text: str, value: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text, re.I) is not None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="spaced:0.8b-db")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434")
    ap.add_argument("--db", default=str(REPO / "work" / "facts.db"))
    ap.add_argument("--questions",
                    default=str(REPO / "work" / "db_eval_questions.jsonl"))
    ap.add_argument("--skip-eval", action="store_true", help="run (a)-(c) only")
    ap.add_argument("--limit", type=int, default=0, help="cap fact questions")
    args = ap.parse_args()

    items = [json.loads(l) for l in
             pathlib.Path(args.questions).read_text(encoding="utf-8").splitlines()
             if l.strip()]
    if args.limit:
        items = items[:args.limit]
    print(f"model={args.model} questions={len(items)} db={args.db}", flush=True)

    # -- (a) + (b): through the runtime, one call per question.
    looked = valued = 0
    no_span, wrong_value = [], []
    for it in items:
        spoken, meta = generate(it["question"], args.db, args.model, args.base_url)
        if meta is None:
            no_span.append((it, spoken))
            continue
        looked += 1
        if all(_contains(spoken, v) for v in it["values"]):
            valued += 1
        else:
            wrong_value.append((it, spoken, meta))
    lookup_rate = looked / len(items) if items else 0.0
    value_rate = valued / len(items) if items else 0.0
    print(f"(a) lookup rate: {looked}/{len(items)} = {lookup_rate:.3f} "
          f"(min {LOOKUP_MIN})", flush=True)
    for it, spoken in no_span:
        print(f"    no span: [{it['id']}] {it['question']!r} -> {spoken[:80]!r}",
              flush=True)
    print(f"(b) value correct: {valued}/{len(items)} = {value_rate:.3f} "
          f"(min {VALUE_MIN})", flush=True)
    for it, spoken, meta in wrong_value:
        print(f"    wrong value: [{it['id']}] {it['question']!r} "
              f"want={it['values']} span=({meta['entity']}|{meta['relation']}) "
              f"-> {spoken[:80]!r}", flush=True)

    # -- (c): unlearning. Deterministic pick: the first UNLEARN_ROWS
    # single-valued eval items, sorted by id.
    singles = sorted((it for it in items if it["single"]),
                     key=lambda it: it["id"])[:UNLEARN_ROWS]
    unlearn_db = REPO / "work" / "facts-unlearn.db"
    if unlearn_db.exists():
        unlearn_db.unlink()
    shutil.copy(args.db, unlearn_db)
    db = FactDB(unlearn_db)
    deleted = []
    for it in singles:
        for r in db.find(it["entity_key"], it["relation"]):
            db.delete(r["id"], "s03-unlearn-test")
            deleted.append((it, r["value"]))
    db.close()
    leaks = []
    for it, value in deleted:
        spoken, meta = generate(it["question"], unlearn_db, args.model,
                                args.base_url)
        if _contains(spoken, value):
            leaks.append((it, value, spoken))
    print(f"(c) unlearning: {len(deleted)} rows deleted, "
          f"{len(leaks)}/{len(deleted)} old values produced (max 0)", flush=True)
    for it, value, spoken in leaks:
        print(f"    LEAK: [{it['id']}] {it['question']!r} old={value!r} "
              f"-> {spoken[:80]!r}", flush=True)

    # -- (d): the normal 260-item eval, scored raw against the baseline.
    overall = None
    if not args.skip_eval:
        proc = subprocess.run(
            [sys.executable, str(HERE / "run.py"), "--model", args.model,
             "--convo-system", "modelfile"],
            cwd=REPO, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout[-2000:])
            print(proc.stderr[-2000:], file=sys.stderr)
            sys.exit(f"FATAL: eval/run.py failed (exit {proc.returncode})")
        safe = re.sub(r"[^A-Za-z0-9._-]", "-", args.model) + "-modelfileprompt"
        date = _dt.date.today().isoformat()
        path = HERE / "results" / f"{safe}-{date}.json"
        overall = json.loads(path.read_text(encoding="utf-8"))["summary"]
        print(f"(d) overall: {overall['overall']['right_pct']} "
              f"(min {BASELINE - MARGIN}; baseline spaced:0.8b-lora {BASELINE})",
              flush=True)

    ok = (lookup_rate >= LOOKUP_MIN and value_rate >= VALUE_MIN
          and not leaks and (overall is None
                             or overall["overall"]["right_pct"] >= BASELINE - MARGIN))
    print(f"RUN_DB {'OK' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()