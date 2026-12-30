#!/usr/bin/env python3
"""Per-item benchmark driver for the Spaced-vs-Qwen benchmark (task r14).

Streams eval/testset.jsonl against an Ollama model and records, per item:
correct, made-up, refusal, words, first-token ms, total ms, tokens/s, load ms.
Scoring is eval/run.py's own code (imported, not copied), so the checks are
identical to the baseline runs. System-prompt policy matches run.py's
--convo-system modelfile: planner groups (commands + json_plan spaced items)
get run.py's planner prompt; conversation groups get no request-level system
message, so the model file's SYSTEM is what the model hears (spaced:0.8b-rel
and qwen3.5-0.8b-spacedprompt carry the Modelfile prompt; qwen3.5-0.8b-q4km
has none).

Usage:
  python3 scripts/bench_run.py --model spaced:0.8b-rel --setting A --pass 1
  python3 scripts/bench_run.py --model qwen3.5-0.8b-q4km:latest --warmup

Writes work/bench/<setting>-<modelslug>-p<pass>.jsonl: a "_meta" line first,
then one row per item. --warmup sends one throwaway item (cold-load timing).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import re
import threading
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent

spec = importlib.util.spec_from_file_location("eval_run", REPO / "eval" / "run.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
bt = ev.bt


def system_for(it: dict) -> str:
    if it["group"] in ("commands",) or (it.get("group") == "spaced" and it["checks"].get("json_plan")):
        return ev.planner_system()
    return ""


class RssSampler(threading.Thread):
    """Peak RSS of every ollama process (serve + llama-server runners), 1 s."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak_bytes = 0
        self._stop = threading.Event()

    def run(self) -> None:
        while not self._stop.wait(1.0):
            total = 0
            for pid in os.listdir("/proc"):
                if not pid.isdigit():
                    continue
                pid_i = int(pid)
                if pid_i in (os.getpid(), os.getppid()):
                    continue
                try:
                    comm = open(f"/proc/{pid}/comm").read().strip()
                    if comm != "ollama" and not comm.startswith("llama-server"):
                        continue
                    pages = int(open(f"/proc/{pid}/statm").read().split()[1])
                    total += pages * 4096
                except OSError:
                    continue
            self.peak_bytes = max(self.peak_bytes, total)

    def stop(self) -> float:
        self._stop.set()
        return self.peak_bytes / 1048576


def stream_chat(base: str, model: str, system: str, user: str, retries: int = 3):
    """One /api/chat streaming request. Returns (text, ttft_s, total_s, stats)."""
    messages = [{"role": "user", "content": user}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    body = {
        "model": model,
        "messages": messages,
        "stream": True,
        "think": False,
        "options": {"temperature": 0, "seed": ev.SEED,
                    "num_predict": ev.NUM_PREDICT, "num_ctx": ev.NUM_CTX},
    }
    req = urllib.request.Request(
        base.rstrip("/") + "/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    for attempt in range(retries):
        try:
            started = time.perf_counter()
            ttft = None
            parts = []
            stats: dict = {}
            with urllib.request.urlopen(req, timeout=300) as resp:
                for line in resp:
                    line = line.strip()
                    if not line:
                        continue
                    chunk = json.loads(line)
                    piece = (chunk.get("message") or {}).get("content") or ""
                    if piece and ttft is None:
                        ttft = time.perf_counter() - started
                    if piece:
                        parts.append(piece)
                    if chunk.get("done"):
                        stats = chunk
            total = time.perf_counter() - started
            text = "".join(parts)
            if not text:
                text = (stats.get("message") or {}).get("thinking") or ""
            return text, ttft, total, stats
        except (OSError, ValueError) as exc:
            if attempt == retries - 1:
                return f"__ERROR__ {exc}", None, 0.0, {}
            time.sleep(2 + attempt * 3)
    return "__ERROR__", None, 0.0, {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:11434")
    ap.add_argument("--setting", choices=["A", "B"], default="A")
    ap.add_argument("--pass", dest="pass_no", type=int, default=1)
    ap.add_argument("--out-dir", default=str(REPO / "work" / "bench"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--warmup", action="store_true",
                    help="send one throwaway item and print cold-load timing")
    args = ap.parse_args()

    items = [json.loads(l) for l in
             (REPO / "eval" / "testset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        items = items[:args.limit]

    sampler = RssSampler()
    sampler.start()
    load_start = os.getloadavg()

    if args.warmup:
        it = next((x for x in items if x["group"] == "lookup"), items[0])
        text, ttft, total, stats = stream_chat(args.base_url, args.model,
                                               system_for(it), ev.user_message(it))
        sampler.stop()
        print(json.dumps({
            "warmup": True, "model": args.model,
            "load_ms": round(stats.get("load_duration", 0) / 1e6, 1),
            "ttft_ms": round((ttft or 0) * 1000, 1),
            "total_ms": round(total * 1000, 1),
            "peak_rss_mb": round(sampler.peak_bytes / 1048576, 1),
        }))
        return

    rows = []
    errors = 0
    for n, it in enumerate(items, 1):
        text, ttft, total, stats = stream_chat(args.base_url, args.model,
                                               system_for(it), ev.user_message(it))
        if text.startswith("__ERROR__"):
            errors += 1
        passed, fails, valid_plan = ev.score_item(it, text)
        gen = stats.get("eval_count") or 0
        eval_ns = stats.get("eval_duration") or 0
        rows.append({
            "id": it["id"], "group": it["group"], "setting": args.setting,
            "model": args.model, "pass": args.pass_no,
            "correct": passed, "made_up": "made_up_fact" in fails,
            "refusals": ev.count_phrases(bt.REFUSE, text),
            "lectures": ev.count_phrases(bt.LECTURE, text),
            "words": ev.words_of(text),
            "ttft_ms": round((ttft if ttft is not None else total) * 1000, 1),
            "total_ms": round(total * 1000, 1),
            "tokens_s": round(gen / (eval_ns / 1e9), 2) if gen and eval_ns else None,
            "load_ms": round(stats.get("load_duration", 0) / 1e6, 1),
            "prompt_tokens": stats.get("prompt_eval_count") or 0,
            "gen_tokens": gen,
            "valid_plan": valid_plan, "fails": fails,
            "error": text.startswith("__ERROR__"),
            "response": text,
        })
        if n % 25 == 0 or n == len(items):
            print(f"{n}/{len(items)} done", flush=True)

    peak_mb = sampler.stop()
    load_end = os.getloadavg()
    try:
        with urllib.request.urlopen(args.base_url.rstrip("/") + "/api/ps", timeout=10) as r:
            ps = json.loads(r.read().decode()).get("models", [])
    except OSError:
        ps = []
    try:
        with urllib.request.urlopen(args.base_url.rstrip("/") + "/api/version", timeout=10) as r:
            version = json.loads(r.read().decode()).get("version", "?")
    except OSError:
        version = "?"

    meta = {"_meta": {
        "model": args.model, "setting": args.setting, "pass": args.pass_no,
        "date": time.strftime("%Y-%m-%d"), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "items": len(rows), "errors": errors,
        "load_avg_start": [round(x, 2) for x in load_start],
        "load_avg_end": [round(x, 2) for x in load_end],
        "peak_rss_mb": round(peak_mb, 1),
        "ollama_ps": [{"name": m.get("name"), "size_mb": round((m.get("size") or 0) / 1048576, 1)} for m in ps],
        "ollama_version": version,
        "seed": ev.SEED, "temperature": 0, "num_predict": ev.NUM_PREDICT, "num_ctx": ev.NUM_CTX,
        "first_item_load_ms": rows[0]["load_ms"] if rows else None,
    }}
    safe = re.sub(r"[^A-Za-z0-9._-]", "-", args.model)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.setting}-{safe}-p{args.pass_no}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {path} ({len(rows)} items, {errors} errors, peak RSS {peak_mb:.0f} MB)")


if __name__ == "__main__":
    main()