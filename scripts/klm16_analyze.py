#!/usr/bin/env python3
"""r12: per-run extras eval/run.py does not report: p90 latency and repetition
loops (the same 8-word phrase appearing 3+ times inside one reply).

Usage: python3 scripts/klm16_analyze.py eval/results/<a>.json [more.json ...]
"""
import collections
import json
import statistics
import sys


def loop8(words):
    c = collections.Counter(tuple(words[i:i + 8]) for i in range(len(words) - 7))
    worst = c.most_common(1)
    if not worst:
        return False, None
    return worst[0][1] >= 3, worst[0]


def main():
    for path in sys.argv[1:]:
        data = json.load(open(path, encoding="utf-8"))
        res = data["results"]
        lat = sorted(r["latency_s"] for r in res if r["latency_s"] > 0)
        looped = []
        for r in res:
            hit, worst = loop8(r["response"].lower().split())
            if hit:
                looped.append((r["id"], " ".join(worst[0]), worst[1]))
        p90 = lat[int(0.9 * (len(lat) - 1))] if lat else 0
        print(f"{path}\n  items={len(res)} median={statistics.median(lat):.2f}s "
              f"p90={p90:.2f}s max={max(lat):.2f}s loops={len(looped)}")
        for lid, grams, n in looped[:5]:
            print(f"    {lid}: '{grams}' x{n}")


if __name__ == "__main__":
    main()
