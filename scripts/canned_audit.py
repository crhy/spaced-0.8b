#!/usr/bin/env python3
"""Audit the canned-rate hits in one eval/run.py results file (task s01b step 1).

eval/run.py counts an answer as canned when it matches the collapse phrase
family (build_testset.CANNED) OR when the same reply appears more than 3 times
in the run. This splits those two reasons apart and prints them:

  (a) exact phrase-family hits ("I don't know. I can help you choose." & co);
  (b) other replies repeated > 3x, per reply text, with how many DIFFERENT
      prompts got that reply (repeats to the same prompt are not the collapse
      signature) and the item ids.

The metric itself is unchanged: this is a report, not a re-scoring.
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
import build_testset as bt  # noqa: E402  (CANNED regex lives with the test set)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True,
                    help="eval/results/<model>-...json written by eval/run.py")
    args = ap.parse_args()

    doc = json.loads(pathlib.Path(args.results).read_text(encoding="utf-8"))
    res = doc["results"]
    norm = [re.sub(r"\s+", " ", (r["response"] or "")).strip().lower() for r in res]
    rep = collections.Counter(n for n in norm if n)

    phrase = [i for i, n in enumerate(norm) if re.search(bt.CANNED, n)]
    repeat = [i for i, n in enumerate(norm)
              if n and rep[n] > 3 and i not in set(phrase)]
    print(f"{args.results}")
    print(f"items={len(res)} canned_hits={len(phrase) + len(repeat)}")
    print(f"(a) phrase family ({bt.CANNED}): {len(phrase)}")
    for i in phrase:
        print(f"    {res[i]['id']} {res[i]['group']}: {res[i]['response']!r}")

    by_text: dict[str, list[int]] = collections.defaultdict(list)
    for i in repeat:
        by_text[norm[i]].append(i)
    print(f"(b) repeats > 3x, not phrase family: {len(repeat)} "
          f"in {len(by_text)} reply forms")
    for text, idx in sorted(by_text.items(), key=lambda kv: -len(kv[1])):
        prompts = {res[i]["prompt"] for i in idx}
        same = len(idx) - len(prompts)
        groups = collections.Counter(res[i]["group"] for i in idx)
        passed = sum(1 for i in idx if res[i]["passed"])
        print(f"    x{len(idx)} distinct_prompts={len(prompts)} same_prompt_repeat={same} "
              f"passed={passed} groups={dict(groups)} :: {text!r}")
        print(f"        ids: {[res[i]['id'] for i in idx]}")


if __name__ == "__main__":
    main()
