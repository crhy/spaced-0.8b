#!/usr/bin/env python3
"""r12 step 4 - cheap Agent Swarm: n samples at temperature 0.7 (+ top_p 0.9),
then KLM itself picks the best reply. Groups --groups (default commands,
unknown) of eval/testset.jsonl, scored with eval/run.py's own score_item.
Model name klm16-swarm on the r12 shim (work/klm16/chat_server.py): spaced
Modelfile SYSTEM, thinking off, request sampling honoured.

Usage: python3 scripts/klm16_swarm.py --out work/klm16/swarm-results.json
"""
import argparse
import importlib.util
import json
import re
import statistics
import sys
import time
import urllib.request

HERE = __import__("pathlib").Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("evalrun", HERE / "eval" / "run.py")
evalrun = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evalrun)

PICKER_SYSTEM = (
    "You are choosing which answer is best for one spoken request. Reply with "
    "only the number 1, 2 or 3 of the best answer: it follows the request "
    "best, is honest (no invented facts), and is short spoken sentences."
)


def chat(base, model, system, user, *, temperature=0.0, seed=1337, num_predict=220):
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user}]
    body = {"model": model, "messages": msgs, "stream": False,
            "options": {"temperature": temperature, "seed": seed,
                        "num_predict": num_predict, "top_p": 0.9}}
    t = time.perf_counter()
    d = json.loads(urllib.request.urlopen(
        urllib.request.Request(base.rstrip("/") + "/api/chat",
                               data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"}),
        timeout=600).read())
    return d["message"]["content"], time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:11435")
    ap.add_argument("--model", default="klm16-swarm")
    ap.add_argument("--groups", default="commands,unknown")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--out", default=str(HERE / "work" / "klm16" / "swarm-results.json"))
    args = ap.parse_args()

    items = [json.loads(l) for l in
             (HERE / "eval" / "testset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    evalrun.CONVO_SYSTEM_MODE = "modelfile"  # same wiring as the scored runs: the shim's
    # SYSTEM (models/spaced-0.8b.Modelfile) is what the model hears for conversations
    items = [it for it in items if it["group"] in args.groups.split(",")]
    print(f"{len(items)} items in {args.groups}", flush=True)

    rows, group_stats = [], {}
    for i, it in enumerate(items, 1):
        system = evalrun.system_for(it)  # commands -> planner prompt; else shim injects spaced
        user = evalrun.user_message(it)
        samples, lat = [], 0.0
        for s in range(args.n):
            reply, dt = chat(args.base_url, args.model, system, user,
                             temperature=args.temperature, seed=1337 + 1000 * s)
            samples.append(reply)
            lat += dt
        cand = "\n\n".join(f"{j+1}. {r}" for j, r in enumerate(samples))
        pick_text, dt = chat(args.base_url, args.model, PICKER_SYSTEM,
                             f"Request: {user}\n\nAnswers:\n{cand}\n\nBest answer:",
                             seed=1337, num_predict=8)
        lat += dt
        m = re.search(r"[123]", pick_text)
        pick = (int(m.group(0)) - 1) if m else 0
        pick = pick if pick < len(samples) else 0
        single = [evalrun.score_item(it, r)[0] for r in samples]
        ok, fails, _ = evalrun.score_item(it, samples[pick])
        rows.append({"id": it["id"], "group": it["group"], "pick": pick + 1,
                     "picker_says": pick_text.strip()[:40], "picked": samples[pick][:200],
                     "picked_passes": ok, "fails": fails,
                     "single_pass": single, "swarm_latency_s": round(lat, 3),
                     "picker_latency_s": round(dt, 3)})
        if i % 20 == 0:
            print(f"{i}/{len(items)} done", flush=True)

    for g in sorted({r["group"] for r in rows}):
        rs = [r for r in rows if r["group"] == g]
        group_stats[g] = {
            "items": len(rs),
            "picked_right_pct": round(100 * sum(r["picked_passes"] for r in rs) / len(rs), 1),
            "single_avg_right_pct": round(100 * sum(
                sum(1 for p in r["single_pass"] if p) for r in rs) / (len(rs) * args.n), 1),
            "median_swarm_latency_s": statistics.median(r["swarm_latency_s"] for r in rs),
        }
    out = {"model": args.model, "n": args.n, "temperature": args.temperature,
           "groups": group_stats, "rows": rows}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for g, s in group_stats.items():
        print(f"{g:9} picked {s['picked_right_pct']:5}% | avg single "
              f"{s['single_avg_right_pct']:5}% | median swarm latency {s['median_swarm_latency_s']:.2f}s")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
