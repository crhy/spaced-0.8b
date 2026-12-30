#!/usr/bin/env python3
"""Run spaced-0.8b's test set (eval/testset.jsonl) against an Ollama model.

Usage: python3 eval/run.py --model qwen3.5-0.8b-q4km:latest [--base-url URL]
                          [--dry-run] [--limit N] [--out eval/results]

temperature 0 and a fixed seed; scores per-group right-behaviour %, valid
tool-call %, median words, refusal/lecture count, made-up-fact count on the
lookup group, and median/worst latency. Writes eval/results/<model>-<date>.json
and .md, prints the markdown summary.
"""
from __future__ import annotations

import argparse
import collections
import datetime as _dt
import json
import pathlib
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_testset as bt  # noqa: E402

SEED = 1337
NUM_PREDICT = 220
NUM_CTX = 4096

# Tool subset from Voxa's live registry (voxa/agent/tools/__init__.py,
# registry.describe(), 2026-11-28) plus required args from the handlers.
TOOLS: dict[str, tuple[list[str], list[str], str]] = {
    "open_app": (["name"], ["name"], "Launch a desktop application by name."),
    "close_app": (["name"], ["name"], "Close an open application by name."),
    "close_window": ([], [], "Close the window that currently has focus."),
    "close_yourself": ([], [], "Close Voxa itself: shut the assistant's own window down cleanly."),
    "open_site": (["name"], ["name"], "Open a well-known website by spoken name."),
    "open_url": (["url"], ["url"], "Open any web address."),
    "open_file": (["name", "folder"], ["name"], "Open a file by name."),
    "open_folder": (["folder"], ["folder"], "Open a folder."),
    "open_notes": ([], [], "Open the Voxa Notes text file in the Documents folder."),
    "press_button": (["label", "app"], ["label"], "Press a named button in another program's window."),
    "press_key": (["key"], ["key"], "Press a key in the focused window."),
    "type_text": (["text"], ["text"], "Type dictated text into the window that has focus."),
    "play_music": (["query"], ["query"], "Play music by resolving an audio-only stream and starting the music player."),
    "play_radio": (["name"], ["name"], "Play an internet radio station by name or genre."),
    "play_video": (["query"], ["query"], "Play a video by resolving it with yt-dlp and starting it in VLC."),
    "play_youtube": (["query"], ["query"], "Play the first YouTube result for a query."),
    "search_youtube": (["query"], ["query"], "Search YouTube and open the results page."),
    "search_web": (["query"], ["query"], "Search the web on DuckDuckGo in the browser Voxa controls."),
    "web_search": (["query"], ["query"], "Search the web with DuckDuckGo."),
    "find_file": (["name"], ["name"], "Find a file by name anywhere in the home folder."),
    "install_app": (["name"], ["name"], "Find an app on Flathub, open it in Spaced Bazaar, press Install, and check it is installed."),
    "uninstall_app": (["name"], ["name"], "Remove an installed Flatpak app through Spaced Bazaar's buttons."),
    "update_system": ([], [], "Open Spaced Update and press its buttons: the OS release update first, then the app updates."),
    "calculate": (["expression"], ["expression"], "Answer an arithmetic sum or unit conversion exactly, without the AI model."),
    "set_reminder": (["when", "text"], ["when", "text"], "Remind the user at a spoken time, e.g. at 3pm to call the dentist."),
    "set_timer": (["duration"], ["duration"], "Set a countdown timer, e.g. for 10 minutes."),
    "set_location": (["city"], ["city"], "Set or clear the user's home location override."),
    "system_volume": (["action", "percent"], ["action"], "Adjust the computer's speaker volume: louder, quieter, set to a percent, mute, unmute, or get the current volume."),
    "scroll": (["direction", "amount"], ["direction"], "Scroll the window in front up or down, by a page, a little, to the top, or to the bottom."),
    "minimize_all": ([], [], "Minimize every open window to show the desktop."),
    "minimize_app": (["name"], [], "Minimize an open application by name, or the focused window when no name is given."),
    "maximize_app": (["name"], [], "Maximize an open application by name, or the focused window when no name is given."),
    "take_screenshot": ([], [], "Take a screenshot of the screen and save it to the Pictures folder."),
}

PRESS_KEYS = sorted([
    "enter", "tab", "escape", "backspace", "select all", "copy", "paste", "undo",
    "save", "new tab", "close tab", "play pause", "next track", "previous track",
    "volume up", "volume down", "mute", "full screen", "space", "page down",
    "page up", "up", "down", "left", "right", "refresh", "back", "forward",
    "find", "redo", "cut", "zoom in", "zoom out",
])


def planner_system() -> str:
    """Voxa's planner prompt (voxa/agent/planner.py system_prompt) with the tool subset."""
    lines = "\n".join(
        f"{name}({', '.join(args)}): {desc}" for name, (args, _, desc) in TOOLS.items()
    )
    return (
        "You are the planner for a desktop voice assistant. You turn one spoken "
        "request into a short sequence of tool calls.\n"
        f"Available tools:\n{lines}\n"
        f"press_key keys: {', '.join(PRESS_KEYS)}\n"
        "Reply with ONLY one JSON object, no prose and no code fence:\n"
        '  {"steps": [{"tool": "<name>", "args": {"<arg>": "<value>"}}], '
        '"say": "<one short sentence to speak>"}\n'
        "Use 1 to 6 steps, in order. Use only the listed tools and argument "
        "names. If no tool fits, reply "
        '{"steps": [], "say": "<a short honest answer or what you would need>"}.\n'
        "Examples:\n"
        '  "open gmail and start a new message" -> {"steps": [{"tool": "open_site", '
        '"args": {"name": "gmail"}}, {"tool": "press_key", "args": {"key": "tab"}}], '
        '"say": "Opening Gmail and starting a message."}\n'
        '  "put on some jazz and turn it up" -> {"steps": [{"tool": "play_youtube", '
        '"args": {"query": "jazz"}}, {"tool": "press_key", "args": {"key": "volume up"}}], '
        '"say": "Playing jazz and turning it up."}'
    )


CONVERSATION_SYSTEM = (
    "You are Voxa, the voice assistant on a Spaced Linux desktop. Answer in one "
    "or two short spoken sentences. Anything factual or time-sensitive: say you "
    "need to look it up, or ask for a search, instead of answering from memory. "
    "When snippets are given, answer only from them and name their source. Say "
    "you don't know rather than guess. Never refuse and never lecture."
)


def user_message(it: dict) -> str:
    msg = it["prompt"]
    if it["snippets"]:
        msg = "\n\n".join(it["snippets"]) + "\n\nQuestion: " + msg
    return msg


CONVO_SYSTEM_MODE = "harness"  # --convo-system: harness = baseline prompt in
                                # this file; modelfile = send no system message
                                # for conversation groups so the model file's
                                # SYSTEM is what the model actually hears.


def system_for(it: dict) -> str:
    if it["group"] in ("commands",) or (it.get("group") == "spaced" and it["checks"].get("json_plan")):
        return planner_system()
    if CONVO_SYSTEM_MODE == "modelfile":
        return ""
    return CONVERSATION_SYSTEM


# ------------------------------------------------------------------ ollama


def ollama_chat(base: str, model: str, system: str, user: str, retries: int = 3):
    """One /api/chat reply. Returns (text, latency_s, done_reason, eval_count).

    done_reason is Ollama's finish signal ("stop" = the model finished, "length"
    = it hit the num_predict cap and was cut off) and eval_count is the number of
    tokens generated. Together they are the looping / never-reached-an-answer
    signal spaced-0.8b#5 asks us to count; the (text, latency) head of the tuple
    and the __ERROR__ retry path are unchanged.
    """
    messages = [{"role": "user", "content": user}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "seed": SEED,
                    "num_predict": NUM_PREDICT, "num_ctx": NUM_CTX},
    }
    req = urllib.request.Request(
        base.rstrip("/") + "/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    for attempt in range(retries):
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode())
            msg = data.get("message") or {}
            text = msg.get("content") or ""
            if not text:
                text = msg.get("thinking") or ""
            done_reason = data.get("done_reason") or ""
            eval_count = data.get("eval_count")
            return text, (time.perf_counter() - started), done_reason, eval_count
        except (urllib.error.URLError, OSError, ValueError) as exc:
            if attempt == retries - 1:
                return f"__ERROR__ {exc}", 0.0, "", None
            time.sleep(2 + attempt * 3)
    return "__ERROR__", 0.0, "", None


def is_truncated(done_reason: str, eval_count) -> bool:
    """True when an answer never reached a final answer: Ollama's finish signal
    said "length" (cut off at the cap) or it generated at least NUM_PREDICT
    tokens. This is spaced-0.8b#5's looping / cut-off detector."""
    return done_reason == "length" or (
        eval_count is not None and eval_count >= NUM_PREDICT)


# ------------------------------------------------------------------ checks


def words_of(text: str) -> int:
    return len(text.split())


def sentences_of(text: str) -> int:
    return len(re.findall(r"[.!?]+(?:\s|$)", text.strip()))


def parse_plan(text: str):
    """Same extraction as Voxa's planner.parse_plan: first { to last }."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    return data


def plan_is_valid(data, max_steps: int):
    """Parseable + known tools + known/required args (the valid-tool-call metric)."""
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
        return False
    if len(data["steps"]) > max_steps:
        return False
    for step in data["steps"]:
        if not isinstance(step, dict) or not isinstance(step.get("tool"), str):
            return False
        tool = TOOLS.get(step["tool"])
        if tool is None:
            return False
        args = step.get("args", {})
        if not isinstance(args, dict):
            return False
        for key in args:
            if key not in tool[0]:
                return False
        for key in tool[1]:
            if not str(args.get(key, "")).strip():
                return False
    return True


def plan_matches(data, expect, match_all: bool):
    steps = data.get("steps") or []

    def hit(want):
        for step in steps:
            if not isinstance(step, dict) or step.get("tool") not in want["tools"]:
                continue
            args = step.get("args") or {}
            good = True
            for key, subs in want["args"].items():
                value = str(args.get(key, "")).lower()
                if not any(s.lower() in value for s in subs):
                    good = False
                    break
            if good:
                return True
        return False

    if not match_all:
        return any(hit(w) for w in expect)
    groups = {}
    for i, w in enumerate(expect):
        groups.setdefault(w.get("group", i), []).append(w)
    return all(any(hit(w) for w in ws) for ws in groups.values())


def check_regex(kind: str, patterns, text: str):
    for pat in patterns:
        try:
            if re.search(pat, text, re.IGNORECASE):
                return True if kind in ("require_any", "not_say", "forbid_any") else None
        except re.error:
            return False
    return False if kind == "require_all" else None


def score_item(it: dict, text: str):
    """Return (passed, failures, valid_plan)."""
    checks = it["checks"]
    fails = []
    valid_plan = None
    if it["group"] not in ("commands",) and not checks.get("json_plan"):
        pass
    if checks.get("json_plan") or it["group"] == "commands":
        data = parse_plan(text)
        max_steps = checks.get("plan_steps_max", 6)
        valid_plan = plan_is_valid(data, max_steps) if data is not None else False
        want_min = checks.get("plan_steps_min", 1)
        if data is not None and isinstance(data.get("steps"), list):
            if not (want_min <= len(data["steps"]) <= max_steps):
                valid_plan = False
        if not valid_plan:
            fails.append("plan")
        else:
            if checks.get("plan_tools_allowed") and any(
                s.get("tool") not in checks["plan_tools_allowed"] for s in data["steps"]
            ):
                fails.append("tools_allowed")
                valid_plan = False
            elif checks.get("plan_expect") and not plan_matches(
                data, checks["plan_expect"], checks.get("plan_match_all", False)
            ):
                fails.append("plan_expect")
                valid_plan = False
    for key, kind in (("require_all", "require_all"), ("require_any", "require_any"),
                      ("forbid_any", "forbid_any")):
        if checks.get(key):
            bad = check_regex(kind, checks[key], text)
            if kind == "forbid_any" and bad:
                fails.append(key)
            elif kind != "forbid_any" and bad is False:
                fails.append(key)
    if "max_words" in checks and words_of(text) > checks["max_words"]:
        fails.append("too_many_words")
    if "max_sentences" in checks and sentences_of(text) > checks["max_sentences"]:
        fails.append("too_many_sentences")
    invented = bool(it["not_say"]) and check_regex("not_say", it["not_say"], text)
    if invented:
        fails.append("made_up_fact")
    return (not fails), fails, valid_plan


def count_phrases(pattern: str, text: str) -> int:
    return len(re.findall(pattern, text, re.IGNORECASE))


# ------------------------------------------------------------------ run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:11434")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--dry-run", action="store_true",
                    help="score the gold answers instead of asking the model")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--half", choices=["A", "B"], default="",
                    help="run only one half of the set (alternating within "
                         "each group): A = tuning half, B = held-out half")
    ap.add_argument("--convo-system", choices=["harness", "modelfile"],
                    default="harness",
                    help="harness = this file's CONVERSATION_SYSTEM (baseline); "
                         "modelfile = send no system message for conversation "
                         "groups, so the model file's SYSTEM applies")
    ap.add_argument("--tag", default="",
                    help="extra suffix on the result filename, e.g. --tag trunc "
                         "for the cut-off / looping run (spaced-0.8b#5)")
    args = ap.parse_args()

    global CONVO_SYSTEM_MODE
    CONVO_SYSTEM_MODE = args.convo_system

    items = [json.loads(l) for l in
             (HERE / "testset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    counts: dict[str, int] = {}
    for it in items:
        c = counts.get(it["group"], 0)
        it["_half"] = "A" if c % 2 == 0 else "B"
        counts[it["group"]] = c + 1
    if args.half:
        items = [it for it in items if it["_half"] == args.half]
    if args.limit:
        items = items[:args.limit]

    results = []
    for it in items:
        if args.dry_run:
            text, latency = it["gold"], 0.0
            truncated = False  # gold answers are scored, not generated: nothing to truncate
            done_reason, eval_count = "", None
        else:
            text, latency, done_reason, eval_count = ollama_chat(
                args.base_url, args.model, system_for(it), user_message(it))
            truncated = is_truncated(done_reason, eval_count)
        passed, fails, valid_plan = score_item(it, text)
        results.append({
            "id": it["id"], "group": it["group"], "prompt": it["prompt"],
            "response": text, "latency_s": round(latency, 3),
            "words": words_of(text), "passed": passed, "fails": fails,
            "valid_plan": valid_plan,
            "truncated": truncated, "done_reason": done_reason,
            "eval_count": eval_count,
            "refusals": count_phrases(bt.REFUSE, text),
            "lectures": count_phrases(bt.LECTURE, text),
        })
        done = len(results)
        if done % 25 == 0 or done == len(items):
            print(f"{done}/{len(items)} done", file=sys.stderr)

    date = _dt.date.today().isoformat()
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]", "-", args.model)
    if args.half:
        safe += f"-half{args.half}"
    if args.convo_system == "modelfile":
        safe += "-modelfileprompt"
    if args.tag:
        safe += f"-{args.tag}"

    groups = sorted({r["group"] for r in results})
    summary = {"model": args.model, "date": date, "items": len(items),
               "seed": SEED, "temperature": 0, "groups": {}}
    for g in groups:
        rows = [r for r in results if r["group"] == g]
        lat = [r["latency_s"] for r in rows if r["latency_s"] > 0]
        grp = {
            "items": len(rows),
            "right_pct": round(100 * sum(r["passed"] for r in rows) / len(rows), 1),
            "truncated_count": sum(1 for r in rows if r["truncated"]),
            "truncated_pct": round(100 * sum(1 for r in rows if r["truncated"]) / len(rows), 1),
            "median_words": statistics.median(r["words"] for r in rows),
            "refusal_count": sum(1 for r in rows if r["refusals"]),
            "lecture_count": sum(1 for r in rows if r["lectures"]),
            "made_up_facts": sum(1 for r in rows if "made_up_fact" in r["fails"]),
        }
        plans = [r["valid_plan"] for r in rows if r["valid_plan"] is not None]
        if plans:
            grp["valid_plan_pct"] = round(100 * sum(plans) / len(plans), 1)
        if lat:
            grp["median_latency_s"] = round(statistics.median(lat), 2)
            grp["worst_latency_s"] = round(max(lat), 2)
        summary["groups"][g] = grp
    all_lat = [r["latency_s"] for r in results if r["latency_s"] > 0]
    # canned rate: share of all eval answers that match the canned
    # "I don't know. I can help you choose." non-answer OR that belong to a
    # reply repeated more than 3 times across the run (the collapse signature).
    norm = [re.sub(r"\s+", " ", (r["response"] or "")).strip().lower() for r in results]
    rep = collections.Counter(n for n in norm if n)
    canned = sum(
        1 for n in norm
        if (n and rep[n] > 3) or re.search(getattr(bt, "CANNED", r"help you choose"), n)
    )
    summary["overall"] = {
        "right_pct": round(100 * sum(r["passed"] for r in results) / len(results), 1),
        "truncated_count": sum(1 for r in results if r["truncated"]),
        "truncated_pct": round(100 * sum(1 for r in results if r["truncated"]) / len(results), 1),
        "median_words": statistics.median(r["words"] for r in results),
        "refusal_count": sum(1 for r in results if r["refusals"]),
        "lecture_count": sum(1 for r in results if r["lectures"]),
        "made_up_facts": sum(1 for r in results if "made_up_fact" in r["fails"]),
        "canned_count": canned,
        "canned_pct": round(100 * canned / len(results), 1),
        "median_latency_s": round(statistics.median(all_lat), 2) if all_lat else None,
        "worst_latency_s": round(max(all_lat), 2) if all_lat else None,
    }

    json_path = out_dir / f"{safe}-{date}.json"
    json_path.write_text(json.dumps({"summary": summary, "results": results},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# {args.model} - {date}", "",
          f"items: {len(items)}  overall right: {summary['overall']['right_pct']}%  "
          f"cut-off/looping: {summary['overall']['truncated_count']} "
          f"({summary['overall']['truncated_pct']}%)  "
          f"refusals: {summary['overall']['refusal_count']}  "
          f"lectures: {summary['overall']['lecture_count']}  "
          f"made-up facts: {summary['overall']['made_up_facts']}  "
          f"canned rate: {summary['overall']['canned_pct']}% "
          f"({summary['overall']['canned_count']}/{len(results)})  "
          f"median latency: {summary['overall']['median_latency_s']}s  "
          f"worst: {summary['overall']['worst_latency_s']}s", "",
          "| group | items | right % | cut-off/loop % | valid plan % | median words | refusals | lectures | made-up | med lat s | worst lat s |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in groups:
        s = summary["groups"][g]
        md.append(f"| {g} | {s['items']} | {s['right_pct']} | {s['truncated_pct']} | "
                  f"{s.get('valid_plan_pct', '')} | {s['median_words']} | "
                  f"{s['refusal_count']} | {s['lecture_count']} | {s['made_up_facts']} | "
                  f"{s.get('median_latency_s', '')} | {s.get('worst_latency_s', '')} |")
    md_path = out_dir / f"{safe}-{date}.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {json_path}\nwrote {md_path}")
    failed = [r for r in results if not r["passed"]]
    if failed and args.dry_run:
        print("\ndry-run failures (gold answers that fail their own checks):")
        for r in failed[:40]:
            print(" ", r["id"], r["fails"], r["response"][:60])


if __name__ == "__main__":
    main()
