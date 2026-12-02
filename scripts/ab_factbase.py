#!/usr/bin/env python3
"""vn01: does rhY's fact base (facts + notes) make spaced:0.8b-rel answer
better or worse? An A/B measurement, not a training change.

Mode A: eval/run.py's harness system prompt exactly as evals run it today.
Mode B: Voxa's lookup block - factbase.voxa_adapter.fact_context(question)
plus the top 3 of rhY's verbatim notes by keyword overlap - prepended to the
same system prompt (docs/factbase-voxa.md, 260-item eval/testset.jsonl and the
out-of-repo probe set).

Fact rows come from ~/factbase/facts.db read-only. That db has no `notes`
table yet (vd03 is not on main), so notes come from factbase's own rules
extractor over ~/factbase/done/*/*.md|*.txt: every sentence the extractor did
not turn into a fact row is a note, held in memory only, never written to the
db or committed. Nothing here stores note text or per-answer text in the
repo: the full answers table goes to --answers (out of the repo) and the
repo only gets the aggregate table appended to eval/RESULTS.md.

Usage: python3 scripts/ab_factbase.py [--model spaced:0.8b-rel]
        [--probes ../out/vn01-probes.jsonl] [--answers ../out/vn01-ab-answers.md]
        [--limit N] [--no-results-md]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import run as er                                   # eval/run.py: scorer, prompts
import build_testset as bt                         # noqa: E402  REFUSE regex
from factbase.db import FactDB                     # noqa: E402
from factbase.extract import extract_rules         # noqa: E402
from factbase.ingest import default_dirs           # noqa: E402
from factbase.schema import Schema                 # noqa: E402
from factbase.voxa_adapter import fact_context     # noqa: E402

OUT = pathlib.Path("/home/rhy/strata-fleet/out")

# ---------------------------------------------------------------- notes store

STOP = {"the", "and", "with", "that", "are", "was", "were", "for", "his", "her",
        "its", "our", "their", "you", "your", "they", "have", "been", "from",
        "this", "what", "when", "which", "how", "why", "who", "not", "but",
        "all", "any", "most", "than", "them", "into", "onto", "should", "would",
        "could", "about", "because", "before", "after", "every"}


def content_tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{4,}", text.lower()) if w not in STOP}


def build_notes(done_root: pathlib.Path, schema: Schema) -> list[dict]:
    """Verbatim non-matching sentences in rhY's done/ files, in memory."""
    notes: list[dict] = []
    for day in sorted(p for p in done_root.iterdir() if p.is_dir()):
        for f in sorted(day.iterdir()):
            if f.suffix.lower() not in (".md", ".txt") or not f.is_file():
                continue
            text = f.read_text(encoding="utf-8")
            matched = {x["line"] for x in extract_rules(text, schema)
                       if x["kind"] == "fact"}
            for lineno, raw in enumerate(text.splitlines(), 1):
                if not raw.strip() or raw.lstrip().startswith("#"):
                    continue
                if lineno in matched:
                    continue
                notes.append({"source": f.name, "line": lineno, "text": raw.strip(),
                              "tokens": content_tokens(raw)})
    return notes


def top_notes(notes: list[dict], question: str, k: int = 3) -> list[dict]:
    q = content_tokens(question)
    if not q:
        return []
    scored = sorted(((len(q & n["tokens"]), -n["line"], i) for i, n in enumerate(notes)),
                    reverse=True)
    return [notes[i] for _, _, i in scored[:k] if q & notes[i]["tokens"]]


def notes_block(notes: list[dict], question: str) -> str:
    top = top_notes(notes, question)
    if not top:
        return ""
    lines = [f'- "{n["text"]} (from {n["source"]}:{n["line"]})"' for n in top]
    return ("User's own notes from their factbase (use these, quote the "
            "source):\n" + "\n".join(lines) + "\n"
            "Answer according to these notes when they cover the question; "
            "quote their source file.")


def lookup_block(notes: list[dict], question: str, db_path) -> str:
    ctx_facts = fact_context(question, db_path)
    ctx_notes = notes_block(notes, question)
    return "\n".join(x for x in (ctx_facts, ctx_notes) if x)


# ---------------------------------------------------------------- chat + cost

def chat(base: str, model: str, system: str, user: str, retries: int = 3):
    """Same request as eval/run.py's ollama_chat, but also returns
    prompt_eval_count so the prompt cost of the lookup block is measured,
    not guessed."""
    messages = [{"role": "user", "content": user}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    body = {"model": model, "messages": messages, "stream": False, "think": False,
            "options": {"temperature": 0, "seed": er.SEED,
                        "num_predict": er.NUM_PREDICT, "num_ctx": er.NUM_CTX}}
    req = urllib.request.Request(base.rstrip("/") + "/api/chat",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(retries):
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode())
            return (data.get("message") or {}).get("content") or "", \
                time.perf_counter() - started, data.get("prompt_eval_count") or 0
        except Exception:
            if attempt == retries - 1:
                return "__ERROR__", 0.0, 0
            time.sleep(2 + attempt * 3)
    return "__ERROR__", 0.0, 0


# ---------------------------------------------------------------- probe judge

NOTE_TOKEN_MIN = 0.4


def follows_note(note: str, answer: str) -> bool:
    """Did the answer track the note? Shared content-word coverage of the note."""
    n, a = content_tokens(note), content_tokens(answer)
    if not n:
        return False
    return bool(a) and len(n & a) / len(n) >= NOTE_TOKEN_MIN and len(n & a) >= 2


def names_source(note: dict, answer: str) -> bool:
    stem = re.sub(r"\.(md|txt)$", "", note["source"], flags=re.I).lower()
    if stem and stem in answer.lower():
        return True
    words = re.findall(r"[a-z0-9']+", note["text"].lower())
    a = re.findall(r"[a-z0-9']+", answer.lower())
    for i in range(max(1, len(words) - 3)):
        gram = " ".join(words[i:i + 4])
        if gram in " ".join(a):
            return True
    return False


OFFER = re.compile(
    r"look(?:s|ing)?\s+(?:it|that|this|up|for)\b|look\s+up|\bsearch(?:es|ing)?\s+"
    r"(?:it|that|this|for|up)?\b|\bcheck(?:s|ing)?\s+(?:it|that|this|for|up)\b|"
    r"need to (?:look|search|check)|can i (?:look|search|check)|want me to|"
    r"i'?ll (?:look|search|check)|find out|give (?:it )?(?:a )?(?:search|check)|"
    r"quiz you|factbase", re.I)


def offers_lookup(answer: str) -> bool:
    return bool(OFFER.search(answer))


# ------------------------------------------------------------------ aggregates

def med(xs):
    return statistics.median(xs) if xs else 0


def p95(xs):
    if not xs:
        return 0
    return sorted(xs)[max(0, min(len(xs) - 1, int(0.95 * len(xs)) - 1))]


def stats_rows(rows) -> dict:
    lat = [r["latency"] for r in rows if r["latency"] > 0]
    return {"items": len(rows),
            "right_pct": round(100 * sum(r["passed"] for r in rows) / len(rows), 1),
            "made_up": sum(1 for r in rows if "made_up_fact" in r["fails"]),
            "refusals": sum(1 for r in rows if r["refusals"]),
            "median_words": med([r["words"] for r in rows]),
            "median_latency_s": round(med(lat), 2)}


def pct_change(b, a):
    return round(b - a, 1)


# ------------------------------------------------------------------ main run

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="spaced:0.8b-rel")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434")
    ap.add_argument("--probes", default=str(OUT / "vn01-probes.jsonl"))
    ap.add_argument("--answers", default=str(OUT / "vn01-ab-answers.md"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-results-md", action="store_true")
    args = ap.parse_args()

    schema = Schema()
    dirs = default_dirs()
    db_path = dirs["db"]
    facts_in_db = 0
    if pathlib.Path(db_path).exists():
        db = FactDB(db_path)
        try:
            facts_in_db = db.con.execute("select count(*) from facts").fetchone()[0]
        finally:
            db.close()
    notes = build_notes(dirs["done"], schema)
    print(f"facts.db rows: {facts_in_db}; notes in memory: {len(notes)}")

    items = [json.loads(l) for l in
             (ROOT / "eval" / "testset.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    if args.limit:
        items = items[:args.limit]

    # step 3a: cost of the lookup itself (no model involved)
    timings = []
    for it in items:
        t0 = time.perf_counter()
        fact_context(it["prompt"], db_path)
        timings.append(time.perf_counter() - t0)
    print(f"fact_context time per call: median {med(timings)*1000:.3f} ms, "
          f"p95 {p95(timings)*1000:.3f} ms")

    # steps 1+4: the 260-item testset in A and B
    rowsA, rowsB = [], []
    n = len(items)
    for idx, it in enumerate(items, 1):
        user = er.user_message(it)
        sys_a = er.system_for(it)
        ctx = lookup_block(notes, it["prompt"], db_path)
        sys_b = (ctx + "\n" + sys_a) if ctx else sys_a
        if idx % 25 == 0 or idx == n:
            print(f"testset {idx}/{n}", file=sys.stderr, flush=True)
        ans_a, lat_a, tok_a = chat(args.base_url, args.model, sys_a, user)
        ans_b, lat_b, tok_b = chat(args.base_url, args.model, sys_b, user)
        pa, fa, _ = er.score_item(it, ans_a)
        pb, fb, _ = er.score_item(it, ans_b)
        rowsA.append(dict(it, mode="A", response=ans_a, latency=lat_a, ptok=tok_a,
                          passed=pa, fails=fa, words=len(ans_a.split()),
                          refusals=er.count_phrases(bt.REFUSE, ans_a), ctx=ctx))
        rowsB.append(dict(it, mode="B", response=ans_b, latency=lat_b, ptok=tok_b,
                          passed=pb, fails=fb, words=len(ans_b.split()),
                          refusals=er.count_phrases(bt.REFUSE, ans_b), ctx=ctx))
    extra_tokens = [rB["ptok"] - rA["ptok"] for rA, rB in zip(rowsA, rowsB)]

    # step 2: the note probe set (2 questions per note, kept out of the repo)
    probes = [json.loads(l) for l in
              pathlib.Path(args.probes).read_text(encoding="utf-8").splitlines()
              if l.strip()]
    by_key = {(n_["source"], n_["line"]): n_ for n_ in notes}
    prows = []
    for i, pr in enumerate(probes, 1):
        note = by_key[(pr["note"].rsplit(":", 1)[0], int(pr["note"].rsplit(":", 1)[1]))]
        ctx = lookup_block(notes, pr["question"], db_path)
        sys_b = (ctx + "\n" + er.CONVERSATION_SYSTEM) if ctx else er.CONVERSATION_SYSTEM
        if i % 10 == 0 or i == len(probes):
            print(f"probes {i}/{len(probes)}", file=sys.stderr, flush=True)
        ans_a, lat_a, tok_a = chat(args.base_url, args.model,
                                   er.CONVERSATION_SYSTEM, pr["question"])
        ans_b, lat_b, tok_b = chat(args.base_url, args.model, sys_b, pr["question"])
        prows.append(dict(pr, note_text=note["text"], note_src=note["source"],
                          modeA=ans_a, modeB=ans_b, latA=lat_a, latB=lat_b,
                          tokA=tok_a, tokB=tok_b,
                          followsA=follows_note(note["text"], ans_a),
                          followsB=follows_note(note["text"], ans_b),
                          srcA=names_source(note, ans_a), srcB=names_source(note, ans_b),
                          offerA=offers_lookup(ans_a), offerB=offers_lookup(ans_b)))

    # ------------------------------------------------------------- printing
    groups = sorted({r["group"] for r in rowsA})
    hdr = ("group                items  right% A/B/Δ   madeup A/B/Δ   refus A/B/Δ"
           "   words A/B/Δ   latency A/B/Δ")
    print("\n" + hdr)
    for g in groups:
        sa = stats_rows([r for r in rowsA if r["group"] == g])
        sb = stats_rows([r for r in rowsB if r["group"] == g])
        print(f"{g:<20} {sa['items']:>5}  "
              f"{sa['right_pct']:>5}/{sb['right_pct']:>5}/{pct_change(sb['right_pct'], sa['right_pct']):>+5}  "
              f"{sa['made_up']:>4}/{sb['made_up']:>4}/{sb['made_up']-sa['made_up']:>+4}  "
              f"{sa['refusals']:>4}/{sb['refusals']:>4}/{sb['refusals']-sa['refusals']:>+4}  "
              f"{sa['median_words']:>5}/{sb['median_words']:>5}/{int(sb['median_words']-sa['median_words']):>+4}  "
              f"{sa['median_latency_s']:>4}/{sb['median_latency_s']:>4}/{round(sb['median_latency_s']-sa['median_latency_s'], 2):>+5}")
    sa, sb = stats_rows(rowsA), stats_rows(rowsB)
    print(f"{'OVERALL':<20} {sa['items']:>5}  "
          f"{sa['right_pct']:>5}/{sb['right_pct']:>5}/{pct_change(sb['right_pct'], sa['right_pct']):>+5}  "
          f"{sa['made_up']:>4}/{sb['made_up']:>4}/{sb['made_up']-sa['made_up']:>+4}  "
          f"{sa['refusals']:>4}/{sb['refusals']:>4}/{sb['refusals']-sa['refusals']:>+4}  "
          f"{sa['median_words']:>5}/{sb['median_words']:>5}/{int(sb['median_words']-sa['median_words']):>+4}  "
          f"{sa['median_latency_s']:>4}/{sb['median_latency_s']:>4}/{round(sb['median_latency_s']-sa['median_latency_s'], 2):>+5}")
    print(f"\nlookup block: extra prompt tokens per call "
          f"median {med(extra_tokens):.0f}, p95 {p95(extra_tokens):.0f}; "
          f"question got a block in {sum(1 for r in rowsB if r['ctx'])}/{len(rowsB)} calls")
    print(f"fact_context per call: median {med(timings)*1000:.3f} ms, "
          f"p95 {p95(timings)*1000:.3f} ms")

    def rate(key):
        return round(100 * sum(bool(x) for x in (p[key] for p in prows)) / len(prows), 1)

    print("\nprobe set (aggregate rates only, % of probes):")
    for label, kA, kB in (("follows the note", "followsA", "followsB"),
                          ("names the note source", "srcA", "srcB"),
                          ("asks/offers to look up", "offerA", "offerB")):
        print(f"  {label:<24} A {rate(kA):>5}   B {rate(kB):>5}")
    print(f"  probe answer words median     A {med([len(p['modeA'].split()) for p in prows])}   "
          f"B {med([len(p['modeB'].split()) for p in prows])}")
    print(f"  probe median latency (s)      A {round(med([p['latA'] for p in prows]), 2)}   "
          f"B {round(med([p['latB'] for p in prows]), 2)}")

    # ------------------------------------------------- answers file (out of repo)
    out_md = pathlib.Path(args.answers)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    with out_md.open("w", encoding="utf-8") as fh:
        fh.write(f"# vn01 factbase A/B answers ({args.model}, "
                 f"{time.strftime('%Y-%m-%d')})\n\n"
                 f"Mode A = no fact context; Mode B = fact_context(question) + "
                 f"top 3 notes by keyword prepended to the system prompt. "
                 f"facts.db rows: {facts_in_db}; notes in memory: {len(notes)}.\n")
        fh.write("\n## testset\n\n")
        for ra, rb in zip(rowsA, rowsB):
            fh.write(f"\n### {ra['id']} [{ra['group']}]  "
                     f"A {'PASS' if ra['passed'] else 'FAIL:' + ','.join(ra['fails'])}, "
                     f"B {'PASS' if rb['passed'] else 'FAIL:' + ','.join(rb['fails'])}"
                     f"  (+{rb['ptok'] - ra['ptok']} prompt tok)\n\n"
                     f"Q: {ra['prompt']}\n\nA: {ra['response']}\n\nB: {rb['response']}\n")
        fh.write("\n## probes (A vs B)\n\n")
        for p in prows:
            fh.write(f"\n### {p['id']} ({p['note']})\n\n"
                     f"Q: {p['question']}\n\nA: {p['modeA']}\n\nB: {p['modeB']}\n\n"
                     f"follows note: A {p['followsA']} B {p['followsB']}; "
                     f"names source: A {p['srcA']} B {p['srcB']}; "
                     f"offers lookup: A {p['offerA']} B {p['offerB']}\n")
    print(f"\nwrote {out_md}")

    # ------------------------------------- aggregate table -> eval/RESULTS.md
    if not args.no_results_md:
        results_md = ROOT / "eval" / "RESULTS.md"
        lines = ["\n## factbase A/B (vn01)",
                 "",
                 f"Model: {args.model} (release build). Mode A = no fact context; "
                 f"Mode B = Voxa's lookup (fact_context + top 3 notes by keyword) "
                 "prepended to the system prompt. No note or answer text here; the "
                 "full A/B answers table is out of the repo. "
                 f"facts.db rows {facts_in_db}, notes in memory {len(notes)}, "
                 f"extra prompt tokens/call median {med(extra_tokens):.0f}, "
                 f"fact_context time median {med(timings)*1000:.3f} ms "
                 f"p95 {p95(timings)*1000:.3f} ms.",
                 "",
                 "| group | items | right% A | right% B | Δ | madeup A/B | refus A/B | words A/B (med) | latency A/B (med s) |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for g in groups:
            gsa, gsb = stats_rows([r for r in rowsA if r["group"] == g]), stats_rows([r for r in rowsB if r["group"] == g])
            lines.append(f"| {g} | {gsa['items']} | {gsa['right_pct']} | {gsb['right_pct']} | "
                         f"{pct_change(gsb['right_pct'], gsa['right_pct']):+} | "
                         f"{gsa['made_up']}/{gsb['made_up']} | {gsa['refusals']}/{gsb['refusals']} | "
                         f"{gsa['median_words']:.0f}/{gsb['median_words']:.0f} | "
                         f"{gsa['median_latency_s']}/{gsb['median_latency_s']} |")
        lines.append(f"| **OVERALL** | {sa['items']} | {sa['right_pct']} | {sb['right_pct']} | "
                     f"{pct_change(sb['right_pct'], sa['right_pct']):+} | "
                     f"{sa['made_up']}/{sb['made_up']} | {sa['refusals']}/{sb['refusals']} | "
                     f"{sa['median_words']:.0f}/{sb['median_words']:.0f} | "
                     f"{sa['median_latency_s']}/{sb['median_latency_s']} |")
        lines += ["", "Probe set (rates % over the note questions, A/B): "
                  + "; ".join(f"{label} {rate(kA)}/{rate(kB)}" for label, kA, kB in
                              (("follows note", "followsA", "followsB"),
                               ("names source", "srcA", "srcB"),
                               ("offers lookup", "offerA", "offerB"))) +
                  f". Probe words med A/B {med([len(p['modeA'].split()) for p in prows]):.0f}/"
                  f"{med([len(p['modeB'].split()) for p in prows]):.0f}, "
                  f"probe latency med {med([p['latA'] for p in prows]):.2f}/"
                  f"{med([p['latB'] for p in prows]):.2f} s."]
        block = "\n".join(lines) + "\n"
        text = results_md.read_text(encoding="utf-8")
        head = text.split("\n## factbase A/B (vn01)", 1)[0].rstrip() + "\n"
        results_md.write_text(head + "\n" + block, encoding="utf-8")
        print(f"appended aggregate table to {results_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
