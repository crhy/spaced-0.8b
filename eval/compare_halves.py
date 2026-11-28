#!/usr/bin/env python3
"""Compare base vs spaced:0.8b per half (z02). Base numbers come from the z01
full-set JSON split with the same alternating rule as eval/run.py --half."""
import json, sys, statistics, glob, pathlib

HERE = pathlib.Path(__file__).resolve().parent
items = [json.loads(l) for l in (HERE/"testset.jsonl").read_text().splitlines() if l.strip()]
half = {}
counts = {}
for it in items:
    c = counts.get(it["group"], 0)
    half[it["id"]] = "A" if c % 2 == 0 else "B"
    counts[it["group"]] = c + 1

def load(path):
    return json.load(open(path))["results"]

def stats(rows, label):
    n = len(rows)
    right = 100*sum(r["passed"] for r in rows)/n
    lat = [r["latency_s"] for r in rows if r["latency_s"] > 0]
    med = statistics.median(lat) if lat else None
    print(f"{label:28s} n={n:3d} right={right:5.1f}% medlat={med if med is None else round(med,3)}s")
    return right, med

base = load(sys.argv[1] if len(sys.argv)>1 else str(HERE/"results/qwen3.5-0.8b-q4km-latest-2026-11-28.json"))
for h in ("A","B"):
    stats([r for r in base if half.get(r["id"])==h], f"base half{h}")
for f in sorted(glob.glob(str(HERE/"results/spaced-0.8b-half*-modelfileprompt-*.json"))):
    h = f.split("half")[1][0]
    stats(load(f), f"spaced half{h}")
