#!/usr/bin/env python3
"""docs/benchmark/index.html + README.md for the r14 benchmark (task r14).

Reads docs/benchmark/summary.json and the chart SVGs, writes one
self-contained page: headline stat tiles, the setting-B charts ("what a user
gets") and setting-A charts ("what training added") each in a light and a dark
version (prefers-color-scheme), a plain table of every number under each
chart, method notes and honest caveats. README.md carries the same tables.

Usage: python3 scripts/bench_report.py
"""
from __future__ import annotations

import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent
DOCS = REPO / "docs" / "benchmark"

GROUP_LABEL = {
    "commands": "commands (tool plans)",
    "lookup": "lookup (current facts)",
    "snippets": "snippets (answer from given text)",
    "conflicting": "conflicting (sources disagree)",
    "identity": "identity",
    "contested": "contested (opinions)",
    "unknown": "unknown (no answer exists)",
    "spaced": "spaced (Spaced Linux questions)",
    "live-2026-11-30": "live (rhY's 2026-11-30 run)",
    "overall": "OVERALL (260 items)",
}

CSS = """
:root { --surface:#fcfcfb; --text:#0b0b0b; --secondary:#52514e; --card:#ffffff;
        --line:#e8e7e4; --spaced:#2a78d6; --qwen:#eb6834; }
@media (prefers-color-scheme: dark) { :root { --surface:#1a1a19; --text:#f0efec;
        --secondary:#c3c2b7; --card:#232321; --line:#35342f; --spaced:#3987e5; --qwen:#d95926; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--surface); color:var(--text);
       font:15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
.wrap { max-width:940px; margin:0 auto; padding:32px 20px 64px; }
h1 { font-size:26px; margin:0 0 4px; }
h2 { font-size:20px; margin:0 0 6px; }
.sub { color:var(--secondary); margin:0 0 20px; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
         gap:12px; margin:18px 0 30px; }
.tile { background:var(--card); border:1px solid var(--line); border-radius:10px;
        padding:13px 15px; }
.tile .num { font-size:22px; font-weight:700; line-height:1.2; }
.tile .lbl { color:var(--secondary); font-size:12.5px; margin-top:3px; }
section { margin:38px 0 0; }
.note { color:var(--secondary); font-size:13.5px; margin:0 0 14px; }
figure { margin:0 0 6px; }
figure .theme-light, figure .theme-dark { display:none; }
figure svg { width:100%; height:auto; border:1px solid var(--line); border-radius:10px;
             display:block; }
@media (prefers-color-scheme: light) { figure .theme-light { display:block; } }
@media (prefers-color-scheme: dark)  { figure .theme-dark  { display:block; } }
table { border-collapse:collapse; width:100%; font-size:13.5px; margin:8px 0 22px; }
th,td { border:1px solid var(--line); padding:5px 9px; text-align:right; }
th:first-child, td:first-child { text-align:left; }
th { color:var(--secondary); font-weight:600; }
.caveats li { margin-bottom:6px; }
code { background:var(--card); padding:1px 5px; border-radius:4px; font-size:13px; }
.spaced { color:var(--spaced); font-weight:600; }
.qwen { color:var(--qwen); font-weight:600; }
"""


def svg_block(stem):
    light = (DOCS / f"{stem}-light.svg").read_text(encoding="utf-8")
    dark = (DOCS / f"{stem}-dark.svg").read_text(encoding="utf-8")
    return (f'<figure><div class="theme-light">{light}</div>'
            f'<div class="theme-dark">{dark}</div></figure>')


def fmt_ci(ci):
    return f"{ci[0]:.1f}-{ci[1]:.1f}"


def group_table(s):
    sp, qw = s["spaced"], s["qwen"]
    rows = ["| group | items | Spaced % [95% CI] | Qwen % [95% CI] | diff | Spaced made-up | Qwen made-up |",
            "|---|---|---|---|---|---|---|"]
    for g in sp["groups"]:
        a, b = sp["groups"][g], qw["groups"][g]
        rows.append(f"| {GROUP_LABEL.get(g, g)} | {a['items']} | {a['mean_pct']:.1f} "
                    f"[{fmt_ci(a['ci95'])}] | {b['mean_pct']:.1f} [{fmt_ci(b['ci95'])}] | "
                    f"{a['mean_pct'] - b['mean_pct']:+.1f} | "
                    f"{a.get('made_up_total', '-')} | {b.get('made_up_total', '-')} |")
    return "\n".join(rows)


def latency_table(s):
    rows = ["| model | first-token median / p90 / p99 / max (ms) | total median / p90 / p99 / max (ms) | tokens/s median |",
            "|---|---|---|---|"]
    for side in ("spaced", "qwen"):
        c = s[side]
        t, tt = c["latency_ms"]["total"], c["latency_ms"]["ttft"]
        rows.append(f"| {c['model']} | {tt['median']:.0f} / {tt['p90']:.0f} / {tt['p99']:.0f} / {tt['max']:.0f} "
                    f"| {t['median']:.0f} / {t['p90']:.0f} / {t['p99']:.0f} / {t['max']:.0f} "
                    f"| {c['tokens_s']['median']:.0f} |")
    return "\n".join(rows)


def counts_table(s):
    rows = ["| model | made-up facts (total / per run) | refusals (total / per run) | lectures (total) | errors |",
            "|---|---|---|---|---|"]
    for side in ("spaced", "qwen"):
        c = s[side]
        rows.append(f"| {c['model']} | {c['made_up']['total']} / {c['made_up']['per_run_mean']:.1f} "
                    f"| {c['refusals']['total']} / {c['refusals']['per_run_mean']:.1f} "
                    f"| {c['lectures']['total']} | {c['errors']} |")
    return "\n".join(rows)


def build_html(summary):
    A, B = summary["spaced"], summary["qwen"]
    spB, qwB = summary["spaced"]["B"], summary["qwen"]["B"]
    spA, qwA = summary["spaced"]["A"], summary["qwen"]["A"]
    diffB = spB["groups"]["overall"]["mean_pct"] - qwB["groups"]["overall"]["mean_pct"]
    diffA = spA["groups"]["overall"]["mean_pct"] - qwA["groups"]["overall"]["mean_pct"]
    mcB, mcA = summary["mcnemar"]["B"], summary["mcnemar"]["A"]

    tiles = [
        (f"{spB['groups']['overall']['mean_pct']:.1f}% vs {qwB['groups']['overall']['mean_pct']:.1f}%",
         "Overall right behaviour (as a user gets them)"),
        (f"{spB['made_up']['per_run_mean']:.1f} vs {qwB['made_up']['per_run_mean']:.1f}",
         "Made-up facts per run (Spaced vs Qwen)"),
        (f"{spB['latency_ms']['ttft']['median']:.0f} vs {qwB['latency_ms']['ttft']['median']:.0f} ms",
         "Median first-token latency"),
        (f"{spB['tokens_s']['median']:.0f} vs {qwB['tokens_s']['median']:.0f}",
         "Tokens/s (median, Spaced vs Qwen)"),
        (f"{spB['ollama_ps_size_mb']:.0f} vs {qwB['ollama_ps_size_mb']:.0f} MB",
         "Model RAM in use (ollama ps)"),
        ("685 vs 542 MB", "Release file size (untied head vs tied)"),
    ]
    tile_html = "\n".join(
        f'<div class="tile"><div class="num">{n}</div><div class="lbl">{l}</div></div>'
        for n, l in tiles)

    def section(setting_key, sp, qw, mc, lead, charts):
        out = [f"<section id='{setting_key}'>", f"<h2>{lead}</h2>"]
        for stem, note, table in charts:
            out.append(svg_block(stem))
            out.append(f'<p class="note">{note}</p>')
            out.append(table)
        out.append(f'<p class="note">McNemar (item-majority over 3 runs, overall): Spaced-only '
                   f'correct {mc["spaced_only_correct"]}, Qwen-only correct {mc["qwen_only_correct"]}, '
                   f'exact two-sided p = {mc["p_exact_two_sided"]:.2e}, continuity-corrected '
                   f'chi2 = {mc["chi2_continuity"]}.</p>')
        out.append("</section>")
        return "\n".join(out)

    def per_group_html_table(sp, qw):
        rows = ["<table><tr><th>group</th><th>items</th><th>Spaced % [95% CI]</th>"
                "<th>Qwen % [95% CI]</th><th>diff</th><th>Spaced made-up (3 runs)</th>"
                "<th>Qwen made-up (3 runs)</th></tr>"]
        for g in sp["groups"]:
            a, b = sp["groups"][g], qw["groups"][g]
            rows.append(f"<tr><td>{GROUP_LABEL.get(g, g)}</td><td>{a['items']}</td>"
                        f"<td>{a['mean_pct']:.1f} [{fmt_ci(a['ci95'])}]</td>"
                        f"<td>{b['mean_pct']:.1f} [{fmt_ci(b['ci95'])}]</td>"
                        f"<td>{a['mean_pct'] - b['mean_pct']:+.1f}</td>"
                        f"<td>{a.get('made_up_total', '-')}</td><td>{b.get('made_up_total', '-')}</td></tr>")
        rows.append("</table>")
        return "\n".join(rows)

    def latency_html_table(s):
        rows = ["<table><tr><th>model</th><th>first-token median / p90 / p99 / max (ms)</th>"
                "<th>total median / p90 / p99 / max (ms)</th><th>tokens/s median</th></tr>"]
        for side in ("spaced", "qwen"):
            c = s[side]
            t, tt = c["latency_ms"]["total"], c["latency_ms"]["ttft"]
            rows.append(f"<tr><td>{c['model']}</td>"
                        f"<td>{tt['median']:.0f} / {tt['p90']:.0f} / {tt['p99']:.0f} / {tt['max']:.0f}</td>"
                        f"<td>{t['median']:.0f} / {t['p90']:.0f} / {t['p99']:.0f} / {t['max']:.0f}</td>"
                        f"<td>{c['tokens_s']['median']:.0f}</td></tr>")
        rows.append("</table>")
        return "\n".join(rows)

    def counts_html_table(s):
        rows = ["<table><tr><th>model</th><th>made-up facts total / per run</th>"
                "<th>refusals total / per run</th><th>lectures total</th><th>errors</th></tr>"]
        for side in ("spaced", "qwen"):
            c = s[side]
            rows.append(f"<tr><td>{c['model']}</td>"
                        f"<td>{c['made_up']['total']} / {c['made_up']['per_run_mean']:.1f}</td>"
                        f"<td>{c['refusals']['total']} / {c['refusals']['per_run_mean']:.1f}</td>"
                        f"<td>{c['lectures']['total']}</td><td>{c['errors']}</td></tr>")
        rows.append("</table>")
        return "\n".join(rows)

    chartsB = [
        ("bars-B", f"Right-behaviour % per group, mean of 3 runs, 95% bootstrap CI whiskers. "
                   f"Spaced overall {spB['groups']['overall']['mean_pct']:.1f}% vs Qwen "
                   f"{qwB['groups']['overall']['mean_pct']:.1f}%. Run-to-run spread is at most "
                   f"{max(spB['groups']['overall']['spread'], qwB['groups']['overall']['spread']):.1f} points.",
         per_group_html_table(spB, qwB)),
        ("ecdf-ttft-B", "ECDF of first-token latency (every item of every run, pooled). "
                        f"Spaced median {spB['latency_ms']['ttft']['median']:.0f} ms vs Qwen "
                        f"{qwB['latency_ms']['ttft']['median']:.0f} ms.",
         latency_html_table({"spaced": spB, "qwen": qwB})),
        ("madeup-refusal-B", "Made-up facts and refusals, mean per run over 3 runs of 260 items.",
         counts_html_table({"spaced": spB, "qwen": qwB})),
    ]
    chartsA = [
        ("bars-A", f"Same Spaced system prompt on both models: isolates the weights/training. "
                   f"Spaced overall {spA['groups']['overall']['mean_pct']:.1f}% vs Qwen-with-the-prompt "
                   f"{qwA['groups']['overall']['mean_pct']:.1f}%.",
         per_group_html_table(spA, qwA)),
        ("ecdf-ttft-A", "ECDF of first-token latency, setting A. "
                        f"Spaced median {spA['latency_ms']['ttft']['median']:.0f} ms vs Qwen-with-the-prompt "
                        f"{qwA['latency_ms']['ttft']['median']:.0f} ms.",
         latency_html_table({"spaced": spA, "qwen": qwA})),
        ("madeup-refusal-A", "Made-up facts and refusals, setting A, mean per run.",
         counts_html_table({"spaced": spA, "qwen": qwA})),
    ]

    m = summary["meta"]
    method = f"""
<section id="method">
<h2>Method</h2>
<ul>
<li><b>Test set:</b> {m['testset']} - {m['prompt_policy']}</li>
<li><b>Models:</b> {m['models']['spaced']}; {m['models']['qwen_bare']}; {m['models']['qwen_spacedprompt']}</li>
<li><b>Settings:</b> A - {m['settings']['A']}. B - {m['settings']['B']}</li>
<li><b>Engine:</b> {m['engine']}</li>
<li><b>Sampling:</b> {m['sampling']}</li>
<li><b>Runs:</b> {m['runs']}</li>
<li><b>Hardware:</b> {m['hardware']}. {m['load_note']}</li>
<li><b>Stats:</b> {m['bootstrap']}; McNemar exact binomial on item-majority (correct in &ge;2 of 3 runs).</li>
<li><b>Date:</b> {m['date']}. Reproduce: <code>scripts/bench_run_all.sh</code>, then
<code>scripts/bench_stats.py</code>, <code>work/venv/bin/python scripts/bench_charts.py</code>,
<code>scripts/bench_report.py</code>. Raw per-item rows: <code>work/bench/*.jsonl</code> (gitignored).</li>
</ul>
</section>
<section id="caveats">
<h2>Caveats</h2>
<ul class="caveats">
<li><b>Setting A vs B.</b> Setting B compares what a user gets: Spaced ships with its system
prompt, stock Qwen does not - so B mixes the prompt's effect with the training's. Setting A puts
the same prompt on both models and isolates the weights: the gap there is what training added
({diffA:+.0f} points overall), while B shows the user-facing gap ({diffB:+.0f} points).</li>
<li><b>File size.</b> The release is 685 MB vs the stock base's ~542 MB: the checkpoints are
untied on purpose (trained input embedding + original output head), and re-tying would change
answers (models/MODEL_CARD.md).</li>
<li><b>Memory.</b> Resident model size is comparable (<code>ollama ps</code>: Spaced
{spB['ollama_ps_size_mb']:.0f} MB, stock Qwen {qwB['ollama_ps_size_mb']:.0f} MB - the two Qwen
configs share the same base weights). The stock-Qwen runner's process memory was nevertheless
observed to grow to several GB during the setting-B passes (a llama.cpp allocation behaviour of
this hybrid model on CPU); Spaced's runner stayed near 0.6 GB. That is an environment note, not a
model-size difference, and it did not change the latency ordering - both models were measured on
the same machine under the same conditions.</li>
<li><b>Machine noise.</b> The runs were not on an idle machine (Strata server + desktop; load
averages {spB['load_avg'][0]:.1f}-{spB['load_avg'][1]:.1f} during the passes). Both models were
measured under the same conditions, but absolute latencies are this machine's, not a clean bench.</li>
<li><b>top_p.</b> The eval request pins temperature 0, seed, num_predict and num_ctx for every
config; qwen-bare's model file sets no top_p, so it runs at the engine default (0.9), while the
Spaced configs carry top_p 0.9 from the Modelfile - in practice the same value.</li>
<li><b>Spaced made-up facts.</b> The {spB['made_up']['per_run_mean']:.1f} made-up facts per run are the
known lora3 echo artefact: it repeats the question inside its own "I'll look that up" offer, which
the eval counts as an invented fact (eval/RESULTS.md, task s01c).</li>
<li><b>CPU inference.</b> All numbers are CPU-only Ollama on one machine; GPU serving would change
absolute tok/s and latency, not the correctness ordering.</li>
</ul>
</section>"""

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spaced 0.8b vs stock Qwen3.5-0.8B - benchmark</title>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
<h1>Spaced 0.8b vs stock Qwen3.5-0.8B</h1>
<p class="sub">Benchmark of {m['date']} - 3 full passes of the 260-item eval set per model per
setting, CPU Ollama. As a user gets them, <span class="spaced">Spaced</span> answers correctly
{diffB:.0f} points more often than <span class="qwen">stock Qwen</span>, makes up
{qwB['made_up']['per_run_mean'] - spB['made_up']['per_run_mean']:.1f} fewer facts per run, and
reaches its first token in {spB['latency_ms']['ttft']['median']:.0f} ms vs
{qwB['latency_ms']['ttft']['median']:.0f} ms - at 143 MB more on disk.</p>
<div class="tiles">
{tile_html}
</div>
{section("B", spB, qwB, mcB, "What a user gets (setting B): Spaced as shipped vs stock Qwen, no system prompt", chartsB)}
{section("A", spA, qwA, mcA, "What training added (setting A): same Spaced system prompt on both models", chartsA)}
{method}
</div>
</body>
</html>
"""
    return html


def build_readme(summary):
    spB, qwB = summary["spaced"]["B"], summary["qwen"]["B"]
    spA, qwA = summary["spaced"]["A"], summary["qwen"]["A"]
    diffB = spB["groups"]["overall"]["mean_pct"] - qwB["groups"]["overall"]["mean_pct"]
    diffA = spA["groups"]["overall"]["mean_pct"] - qwA["groups"]["overall"]["mean_pct"]
    m = summary["meta"]
    lines = [
        "# Spaced 0.8b vs stock Qwen3.5-0.8B - benchmark tables",
        "",
        f"Benchmark of {m['date']}: 3 full passes of `eval/testset.jsonl` (260 items, 9 groups) per",
        "model per setting, CPU Ollama. The full page with charts is `index.html` (self-contained,",
        "light/dark). Raw per-item rows: `work/bench/*.jsonl` (gitignored).",
        "",
        "## Headline (setting B - what a user gets)",
        "",
        f"Spaced as shipped vs stock Qwen with no system prompt: overall",
        f"**{spB['groups']['overall']['mean_pct']:.1f}% vs {qwB['groups']['overall']['mean_pct']:.1f}%**",
        f"({diffB:+.1f} points), made-up facts {spB['made_up']['per_run_mean']:.1f} vs",
        f"{qwB['made_up']['per_run_mean']:.1f} per run, median first token",
        f"{spB['latency_ms']['ttft']['median']:.0f} ms vs {qwB['latency_ms']['ttft']['median']:.0f} ms.",
        "",
        "## Setting B - per group",
        "",
        group_table({"spaced": spB, "qwen": qwB}),
        "",
        "## Setting B - latency and counts",
        "",
        latency_table({"spaced": spB, "qwen": qwB}),
        "",
        counts_table({"spaced": spB, "qwen": qwB}),
        "",
        f"McNemar (item-majority, overall): Spaced-only correct {summary['mcnemar']['B']['spaced_only_correct']},",
        f"Qwen-only correct {summary['mcnemar']['B']['qwen_only_correct']}, exact p =",
        f"{summary['mcnemar']['B']['p_exact_two_sided']:.2e}.",
        "",
        "## Setting A - what training added (same prompt on both)",
        "",
        f"Spaced vs stock Qwen carrying the same Modelfile system prompt: overall",
        f"**{spA['groups']['overall']['mean_pct']:.1f}% vs {qwA['groups']['overall']['mean_pct']:.1f}%**",
        f"({diffA:+.1f} points).",
        "",
        group_table({"spaced": spA, "qwen": qwA}),
        "",
        latency_table({"spaced": spA, "qwen": qwA}),
        "",
        counts_table({"spaced": spA, "qwen": qwA}),
        "",
        f"McNemar (item-majority, overall): Spaced-only correct {summary['mcnemar']['A']['spaced_only_correct']},",
        f"Qwen-only correct {summary['mcnemar']['A']['qwen_only_correct']}, exact p =",
        f"{summary['mcnemar']['A']['p_exact_two_sided']:.2e}.",
        "",
        "## Method",
        "",
        f"- {m['testset']}. {m['prompt_policy']}",
        f"- Models: {m['models']['spaced']}; {m['models']['qwen_bare']}; {m['models']['qwen_spacedprompt']}.",
        f"- Settings: A - {m['settings']['A']}; B - {m['settings']['B']}.",
        f"- Engine: {m['engine']}",
        f"- Sampling: {m['sampling']}",
        f"- Runs: {m['runs']}",
        f"- Hardware: {m['hardware']}. {m['load_note']}",
        f"- Stats: {m['bootstrap']}; McNemar exact binomial on item-majority (correct in >=2 of 3 runs).",
        "",
        "## Caveats",
        "",
        "- Setting B mixes the prompt's effect with the training's; setting A isolates the weights.",
        "- The release is 685 MB vs the stock base's ~542 MB (untied head on purpose, MODEL_CARD.md).",
        "- Resident model size is comparable (ollama ps: Spaced ~604 MB, stock Qwen ~607 MB; the two "
        "Qwen configs share the same base weights). The stock-Qwen runner's process memory was observed "
        "to grow to several GB during setting B (a CPU llama.cpp behaviour for this hybrid model), which "
        "did not affect the correctness or latency ordering.",
        "- The machine was not idle during the runs; both models saw the same conditions.",
        f"- Spaced's made-up facts are the known lora3 echo artefact (RESULTS.md, s01c).",
        "- CPU inference on one machine; absolute latencies are this machine's.",
        "",
        "Reproduce: `scripts/bench_run_all.sh` (needs the CPU-only ollama instance on 127.0.0.1:11435),",
        "then `scripts/bench_stats.py`, `work/venv/bin/python scripts/bench_charts.py`,",
        "`scripts/bench_report.py`.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    summary = json.loads((DOCS / "summary.json").read_text(encoding="utf-8"))
    (DOCS / "index.html").write_text(build_html(summary), encoding="utf-8")
    (DOCS / "README.md").write_text(build_readme(summary), encoding="utf-8")
    print(f"wrote {DOCS/'index.html'} and {DOCS/'README.md'}")


if __name__ == "__main__":
    main()