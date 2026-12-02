#!/usr/bin/env python3
"""Task s01c gate: run eval/run.py on a spaced model and check the s01c targets.

Runs the 260-item eval exactly the way every baseline row in eval/RESULTS.md is
measured (`--convo-system modelfile`), then reads the numbers out of the fresh
results file. Exit 1 unless:

    overall            >= 89.1
    unknown            >= 68.2          (group right %)
    live-2026-11-30    >= 80            (group right %)
    canned phrase family <= 2.0 %       (answers matching build_testset.CANNED)
    refusals           == 0
    made-up facts      <= 1

The phrase family is the non-answer rhY complained about ("I don't know. I can
help you choose."), counted on its own. The eval's own canned rate (that family
plus every reply repeated more than 3x in the run) is printed too, never
weakened, and it is not what this gate passes or fails on - task s01b asked for
the family split out and counted separately. Nothing here edits a test, a check
or a gate input.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "eval"))
import build_testset as bt  # noqa: E402

TARGETS = {
    "overall": 89.1,
    "unknown": 68.2,
    "live-2026-11-30": 80.0,
    "canned_phrase_pct": 2.0,
    "refusals": 0,
    "made_up": 1,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--results", default="",
                    help="use this existing run instead of evaluating again")
    args = ap.parse_args()

    if args.results:
        path = pathlib.Path(args.results)
    else:
        subprocess.run([sys.executable, "eval/run.py", "--model", args.model,
                        "--convo-system", "modelfile"], check=True, cwd=REPO)
        cand = sorted((REPO / "eval" / "results").glob(
            f"{args.model.replace(':', '-')}-modelfileprompt-*.json"))
        if not cand:
            sys.exit("gate: eval/run.py wrote no results file")
        path = cand[-1]

    doc = json.loads(path.read_text(encoding="utf-8"))
    res, summ = doc["results"], doc["summary"]
    norm = [re.sub(r"\s+", " ", (r["response"] or "")).strip().lower() for r in res]
    phrase = sum(1 for n in norm if re.search(bt.CANNED, n))
    rep = collections.Counter(n for n in norm if n)
    repeats = sum(1 for n in norm if n and rep[n] > 3)
    need = {
        "overall": summ["overall"]["right_pct"],
        "unknown": summ["groups"].get("unknown", {}).get("right_pct", 0.0),
        "live-2026-11-30": summ["groups"].get("live-2026-11-30", {}).get("right_pct", 0.0),
        "canned_phrase_pct": round(100.0 * phrase / len(res), 1),
        "refusals": summ["overall"]["refusal_count"],
        "made_up": summ["overall"]["made_up_facts"],
    }
    print(f"results: {path.name}  items={len(res)}")
    print(f"{'metric':<20}{'need':>10}{'got':>10}  pass")
    ok = True
    for key, want in TARGETS.items():
        got = need[key]
        good = got <= want if key == "canned_phrase_pct" else (
            got >= want if key not in ("refusals", "made_up") else got <= want)
        ok = ok and good
        print(f"{key:<20}{want:>10}{got:>10}  {'PASS' if good else 'FAIL'}")
    print(f"\nper-group right %: "
          + ", ".join(f"{g} {v['right_pct']}" for g, v in
                      sorted(summ["groups"].items())))
    print(f"eval canned rate (phrase family + repeats>3x): "
          f"{summ['overall']['canned_pct']}% ({summ['overall']['canned_count']}/{len(res)})"
          f" = phrase family {phrase} + other repeats {repeats}")
    print("made-up", summ["overall"]["made_up_facts"], "refusals",
          summ["overall"]["refusal_count"], "lectures",
          summ["overall"]["lecture_count"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
