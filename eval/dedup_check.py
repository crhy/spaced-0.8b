#!/usr/bin/env python3
"""Report train<->testset dedup counts (task s01 step 3).

Exact and near-duplicate overlap between the eval test set and a training
file. Near-duplicate = lower-cased, punctuation-stripped, content-word token
set with Jaccard >= threshold (default 0.8). Prints counts. With --train2 and
--out it also drops every training row that duplicates a test item and writes
the survivors to --out.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent


def norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def toks(s: str) -> set[str]:
    return {t for t in norm(s).split() if len(t) > 1}


def overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(HERE.parent / "work" / "train.jsonl"))
    ap.add_argument("--testset", default=str(HERE / "testset.jsonl"))
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--train2", default="", help="treat this file as the new train set")
    ap.add_argument("--out", default="", help="write deduped survivors here")
    args = ap.parse_args()

    src = args.train2 or args.train
    test = [json.loads(l) for l in
            pathlib.Path(args.testset).read_text(encoding="utf-8").splitlines() if l.strip()]
    test_n = [(norm(it["prompt"]), toks(it["prompt"])) for it in test]
    train = [json.loads(l) for l in pathlib.Path(src).read_text(encoding="utf-8").splitlines()
             if l.strip()]

    exact = near = both = overlapped = 0
    kept: list[dict] = []
    dropped = 0
    for r in train:
        pn = norm(r.get("prompt", ""))
        rt = toks(r.get("prompt", ""))
        is_exact = any(pn == tn for tn, _ in test_n)
        is_near = any(overlap(rt, tt) >= args.threshold for _, tt in test_n)
        if is_exact:
            exact += 1
        if is_near:
            near += 1
        if is_exact or is_near:
            overlapped += 1
        if (is_exact or is_near) and args.out:
            dropped += 1
        else:
            kept.append(r)

    print(f"train file: {src}  train={len(train)}  test={len(test)}  threshold={args.threshold}")
    print(f"exact matches (train prompt == test prompt):                 {exact}")
    print(f"near-duplicates (>= {args.threshold} token overlap):                {near}")
    print(f"overlapping total (exact OR near, unique rows):              {overlapped}")
    if args.out:
        pathlib.Path(args.out).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")
        print(f"kept {len(kept)} / dropped {dropped} -> {args.out}")


if __name__ == "__main__":
    main()
