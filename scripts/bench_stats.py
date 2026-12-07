#!/usr/bin/env python3
"""Aggregate work/bench/*.jsonl into docs/benchmark/summary.json (task r14).

Per model and setting: per-item correct rate across the 3 passes, per-group and
overall mean right-behaviour % with a 95% bootstrap CI (2000 resamples over
items, percentile method, fixed seed), run-to-run spread, pooled latency
median/p90/p99 of first-token and total ms, tokens/s, made-up/refusal/lecture
totals, peak RSS, model size and load times. McNemar (exact binomial plus a
continuity-corrected chi-square) on item-majority correct/incorrect pairs,
overall, per setting.

Usage: python3 scripts/bench_stats.py
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import random
import statistics

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
BENCH = REPO / "work" / "bench"
OUT = REPO / "docs" / "benchmark" / "summary.json"

BOOTSTRAP = 2000
BOOT_SEED = 20261207

SLUG = {
    "spaced-rel": "spaced-0.8b-rel",
    "qwen-spacedprompt": "qwen3.5-0.8b-spacedprompt",
    "qwen-bare": "qwen3.5-0.8b-q4km-latest",
}
MODEL = {
    "spaced-rel": "spaced:0.8b-rel",
    "qwen-spacedprompt": "qwen3.5-0.8b-spacedprompt",
    "qwen-bare": "qwen3.5-0.8b-q4km:latest",
}
# (setting, side) -> key in SLUG/MODEL
CONFIG = {
    ("A", "spaced"): "spaced-rel",
    ("A", "qwen"): "qwen-spacedprompt",
    ("B", "spaced"): "spaced-rel",
    ("B", "qwen"): "qwen-bare",
}


def percentile(vals, q):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return None
    k = q * (n - 1)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)


def boot_ci(rates):
    """95% percentile CI of the mean, bootstrap over items."""
    rng = random.Random(BOOT_SEED)
    n = len(rates)
    means = []
    for _ in range(BOOTSTRAP):
        total = 0
        for _ in range(n):
            total += rates[rng.randrange(n)]
        means.append(100.0 * total / n)
    means.sort()
    return [round(means[int(0.025 * BOOTSTRAP)], 1),
            round(means[min(int(0.975 * BOOTSTRAP), BOOTSTRAP - 1)], 1)]


def mcnemar(b, c):
    """Exact two-sided binomial p and continuity-corrected chi-square."""
    n = b + c
    if n == 0:
        return 0.0, 1.0
    chi2 = (abs(b - c) - 1) ** 2 / n
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(chi2, 2), round(min(1.0, 2.0 * p), 5)


def load_pass(setting, key, p):
    path = BENCH / f"{setting}-{SLUG[key]}-p{p}.jsonl"
    rows, meta = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if "_meta" in obj:
            meta = obj["_meta"]
        else:
            rows.append(obj)
    if meta is None or not rows:
        raise SystemExit(f"missing or empty pass file: {path}")
    return meta, rows


def main() -> None:
    items = [json.loads(l) for l in
             (REPO / "eval" / "testset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    group_order = list(dict.fromkeys(it["group"] for it in items)) + ["overall"]

    warmups = {}
    log = BENCH / "runall.log"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.startswith('{"warmup"'):
                w = json.loads(line)
                warmups[w["model"]] = w

    # Load all passes once: conf[(setting, side)] = (metas, rows_by_pass, by_id)
    conf_raw = {}
    for (setting, side), key in CONFIG.items():
        metas, rows_by_pass, by_id = {}, {}, {}
        ids = None
        for p in (1, 2, 3):
            meta, rows = load_pass(setting, key, p)
            metas[p] = meta
            rows_by_pass[p] = rows
            by_id[p] = {r["id"]: r for r in rows}
            if ids is None:
                ids = [r["id"] for r in rows]
            elif [r["id"] for r in rows] != ids:
                raise SystemExit(f"pass id mismatch in {setting}/{side} pass {p}")
        conf_raw[(setting, side)] = (metas, rows_by_pass, by_id, ids)

    summary: dict = {"settings": {}, "spaced": {}, "qwen": {}, "mcnemar": {}}
    per_config = {}
    for (setting, side), key in CONFIG.items():
        metas, rows_by_pass, by_id, ids = conf_raw[(setting, side)]
        item_rate = {rid: sum(by_id[p][rid]["correct"] for p in (1, 2, 3)) / 3.0 for rid in ids}
        group_of = {rid: by_id[1][rid]["group"] for rid in ids}
        all_rows = rows_by_pass[1] + rows_by_pass[2] + rows_by_pass[3]

        conf = {"model": MODEL[key], "passes": 3, "items": len(ids), "groups": {}}
        for g in group_order:
            if g == "overall":
                gids = ids
            else:
                gids = [rid for rid in ids if group_of[rid] == g]
            grp_rates = [item_rate[rid] for rid in gids]
            pass_pcts = []
            for p in (1, 2, 3):
                rows_p = rows_by_pass[p] if g == "overall" else [by_id[p][rid] for rid in gids]
                pass_pcts.append(round(100.0 * sum(r["correct"] for r in rows_p) / len(rows_p), 1))
            grp = {
                "items": len(gids),
                "mean_pct": round(100.0 * statistics.mean(grp_rates), 1),
                "ci95": boot_ci(grp_rates),
                "pass_pct": pass_pcts,
                "spread": round(max(pass_pcts) - min(pass_pcts), 1),
            }
            if g != "overall":
                grp["made_up_total"] = sum(by_id[p][rid]["made_up"] for p in (1, 2, 3) for rid in gids)
                grp["refusal_total"] = sum(by_id[p][rid]["refusals"] > 0 for p in (1, 2, 3) for rid in gids)
            conf["groups"][g] = grp

        ttft = [r["ttft_ms"] for r in all_rows]
        total = [r["total_ms"] for r in all_rows]
        toks = [r["tokens_s"] for r in all_rows if r["tokens_s"] is not None]
        conf["latency_ms"] = {
            "ttft": {"median": round(percentile(ttft, 0.5), 1),
                     "p90": round(percentile(ttft, 0.90), 1),
                     "p99": round(percentile(ttft, 0.99), 1),
                     "max": round(max(ttft), 1)},
            "total": {"median": round(percentile(total, 0.5), 1),
                      "p90": round(percentile(total, 0.90), 1),
                      "p99": round(percentile(total, 0.99), 1),
                      "max": round(max(total), 1)},
        }
        conf["tokens_s"] = {"median": round(statistics.median(toks), 1),
                            "mean": round(statistics.mean(toks), 1)} if toks else None
        conf["made_up"] = {"total": sum(r["made_up"] for r in all_rows),
                           "per_run_mean": round(sum(r["made_up"] for r in all_rows) / 3.0, 1)}
        conf["refusals"] = {"total": sum(r["refusals"] > 0 for r in all_rows),
                            "per_run_mean": round(sum(r["refusals"] > 0 for r in all_rows) / 3.0, 1)}
        conf["lectures"] = {"total": sum(r["lectures"] > 0 for r in all_rows),
                            "per_run_mean": round(sum(r["lectures"] > 0 for r in all_rows) / 3.0, 1)}
        conf["errors"] = sum(metas[p]["errors"] for p in (1, 2, 3))
        conf["peak_rss_mb"] = round(max(metas[p]["peak_rss_mb"] for p in (1, 2, 3)))
        # resident size from /api/ps, matching on the tag-stripped model name
        ps_size = None
        base = MODEL[key].split(":")[0]
        for p in (1, 2, 3):
            for m in metas[p].get("ollama_ps", []):
                if m.get("name", "").split(":")[0] == base:
                    ps_size = m["size_mb"]
        if ps_size is None and key == "qwen-bare":
            # qwen-bare shares the stock Qwen3.5 base weights with qwen-spacedprompt and was
            # not listed by /api/ps during its own passes (runner eviction); use the same
            # weights' recorded resident size.
            base = MODEL["qwen-spacedprompt"].split(":")[0]
            for p in (1, 2, 3):
                for m in metas[p].get("ollama_ps", []):
                    if m.get("name", "").split(":")[0] == base:
                        ps_size = m["size_mb"]
        conf["ollama_ps_size_mb"] = ps_size
        conf["load_ms_warmup"] = warmups.get(MODEL[key], {}).get("load_ms")
        conf["load_avg"] = [
            round(min(metas[p]["load_avg_start"][0] for p in (1, 2, 3)), 2),
            round(max(metas[p]["load_avg_end"][0] for p in (1, 2, 3)), 2),
        ]
        conf["date"] = metas[1]["date"]
        conf["ollama_version"] = metas[1]["ollama_version"]
        per_config[(setting, side)] = conf
        summary["spaced" if side == "spaced" else "qwen"][setting] = conf

    # McNemar on item-majority (>=2 of 3 passes correct), overall, per setting
    for setting in ("A", "B"):
        sp_ids = conf_raw[(setting, "spaced")][3]
        sp_by = conf_raw[(setting, "spaced")][2]
        qw_by = conf_raw[(setting, "qwen")][2]
        b = c = both = neither = 0
        for rid in sp_ids:
            s = sum(sp_by[p][rid]["correct"] for p in (1, 2, 3)) >= 2
            q = sum(qw_by[p][rid]["correct"] for p in (1, 2, 3)) >= 2
            if s and q:
                both += 1
            elif s:
                b += 1
            elif q:
                c += 1
            else:
                neither += 1
        chi2, p = mcnemar(b, c)
        summary["mcnemar"][setting] = {
            "spaced_only_correct": b, "qwen_only_correct": c,
            "both_correct": both, "neither_correct": neither,
            "chi2_continuity": chi2, "p_exact_two_sided": p,
        }

    cpu = ""
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except OSError:
        pass
    summary["meta"] = {
        "task": "r14 spaced-vs-qwen benchmark",
        "date": per_config[("B", "spaced")]["date"],
        "testset": "eval/testset.jsonl: 260 items, 9 groups",
        "models": {
            "spaced": "spaced:0.8b-rel (v12.26 release = lora3; GGUF 684,935,520 B, untied head)",
            "qwen_bare": "qwen3.5-0.8b-q4km:latest (stock base; GGUF ~542 MB, tied head)",
            "qwen_spacedprompt": "qwen3.5-0.8b-spacedprompt (stock weights + models/spaced-0.8b.Modelfile SYSTEM, verified byte-identical)",
        },
        "settings": {
            "A": "both models hear the SAME Spaced system prompt (models/spaced-0.8b.Modelfile SYSTEM); isolates what training/weights added",
            "B": "spaced as shipped (its Modelfile prompt) vs stock Qwen with no system prompt; what a user gets",
        },
        "prompt_policy": "commands and json_plan spaced items always get eval/run.py's planner prompt (repo convention since z02), identical for every config; conversation groups get the model file SYSTEM (or none for qwen-bare)",
        "engine": "ollama 0.32.13, CPU-only instance on 127.0.0.1:11435 sharing ~/.ollama/models (the main 11434 server cannot initialise CUDA while the Strata server owns GPU0); never stopped or restarted",
        "sampling": "temperature 0, seed 1337, num_predict 220, num_ctx 4096, think false; streamed /api/chat, first-token ms measured to the first content chunk",
        "runs": "3 full passes per model per setting, interleaved (A-spaced, B-spaced, A-qwen, B-qwen per round); one warmup request per model config before the passes (cold load, discarded)",
        "hardware": f"{os.cpu_count()} cores, {cpu}, 93 GiB RAM",
        "load_note": "machine load was not idle during the runs (Strata server + desktop); per-pass load averages recorded in each meta and summarised per config; both models measured under the same conditions",
        "bootstrap": f"2000 resamples over items, percentile CI, seed {BOOT_SEED}",
        "rss_note": ("peak_rss_mb is the summed RSS of every ollama/llama-server process during "
                     "the pass, not per-model; it is dominated by the stock-Qwen runner, whose "
                     "resident memory was observed to grow to several GB on this CPU build. "
                     "Per-model resident size is ollama_ps_size_mb."),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    for setting in ("A", "B"):
        for side in ("spaced", "qwen"):
            c = per_config[(setting, side)]
            o = c["groups"]["overall"]
            print(f"{setting}/{side:6s} {c['model']:32s} overall {o['mean_pct']}% CI {o['ci95']} "
                  f"spread {o['spread']} made-up {c['made_up']['total']} refusals {c['refusals']['total']} "
                  f"ttft med {c['latency_ms']['ttft']['median']}ms tok/s {c['tokens_s']['median'] if c['tokens_s'] else '-'}")
    print("mcnemar:", json.dumps(summary["mcnemar"]))


if __name__ == "__main__":
    main()