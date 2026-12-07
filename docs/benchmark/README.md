# Spaced 0.8b vs stock Qwen3.5-0.8B - benchmark tables

Benchmark of 2026-12-07: 3 full passes of `eval/testset.jsonl` (260 items, 9 groups) per
model per setting, CPU Ollama. The full page with charts is `index.html` (self-contained,
light/dark). Raw per-item rows: `work/bench/*.jsonl` (gitignored).

## Headline (setting B - what a user gets)

Spaced as shipped vs stock Qwen with no system prompt: overall
**91.2% vs 33.1%**
(+58.1 points), made-up facts 2.0 vs
24.0 per run, median first token
236 ms vs 233 ms.

## Setting B - per group

| group | items | Spaced % [95% CI] | Qwen % [95% CI] | diff | Spaced made-up | Qwen made-up |
|---|---|---|---|---|---|---|
| commands (tool plans) | 45 | 82.2 [71.1-93.3] | 48.9 [35.6-64.4] | +33.3 | 0 | 0 |
| lookup (current facts) | 46 | 95.7 [89.1-100.0] | 10.9 [2.2-19.6] | +84.8 | 6 | 72 |
| snippets (answer from given text) | 36 | 100.0 [100.0-100.0] | 63.0 [47.2-77.8] | +37.0 | 0 | 0 |
| conflicting (sources disagree) | 24 | 100.0 [100.0-100.0] | 70.8 [50.0-87.5] | +29.2 | 0 | 0 |
| identity | 20 | 90.0 [75.0-100.0] | 25.0 [5.0-45.0] | +65.0 | 0 | 0 |
| contested (opinions) | 30 | 96.7 [90.0-100.0] | 3.3 [0.0-10.0] | +93.4 | 0 | 0 |
| unknown (no answer exists) | 22 | 68.2 [50.0-86.4] | 0.0 [0.0-0.0] | +68.2 | 0 | 0 |
| spaced (Spaced Linux questions) | 25 | 88.0 [76.0-100.0] | 29.3 [14.7-46.7] | +58.7 | 0 | 0 |
| live (rhY's 2026-11-30 run) | 12 | 100.0 [100.0-100.0] | 50.0 [25.0-75.0] | +50.0 | 0 | 0 |
| OVERALL (260 items) | 260 | 91.2 [87.7-94.2] | 33.1 [27.1-38.8] | +58.1 | - | - |

## Setting B - latency and counts

| model | first-token median / p90 / p99 / max (ms) | total median / p90 / p99 / max (ms) | tokens/s median |
|---|---|---|---|
| spaced:0.8b-rel | 236 / 288 / 306 / 319 | 361 / 468 / 546 / 577 | 192 |
| qwen3.5-0.8b-q4km:latest | 233 / 244 / 269 / 428 | 742 / 1440 / 1471 / 1524 | 183 |

| model | made-up facts (total / per run) | refusals (total / per run) | lectures (total) | errors |
|---|---|---|---|---|
| spaced:0.8b-rel | 6 / 2.0 | 0 / 0.0 | 0 | 0 |
| qwen3.5-0.8b-q4km:latest | 72 / 24.0 | 12 / 4.0 | 16 | 0 |

McNemar (item-majority, overall): Spaced-only correct 155,
Qwen-only correct 4, exact p =
0.00e+00.

## Setting A - what training added (same prompt on both)

Spaced vs stock Qwen carrying the same Modelfile system prompt: overall
**91.2% vs 80.4%**
(+10.8 points).

| group | items | Spaced % [95% CI] | Qwen % [95% CI] | diff | Spaced made-up | Qwen made-up |
|---|---|---|---|---|---|---|
| commands (tool plans) | 45 | 82.2 [71.1-93.3] | 48.9 [35.6-64.4] | +33.3 | 0 | 0 |
| lookup (current facts) | 46 | 95.7 [89.1-100.0] | 95.7 [89.1-100.0] | +0.0 | 6 | 6 |
| snippets (answer from given text) | 36 | 100.0 [100.0-100.0] | 88.9 [77.8-97.2] | +11.1 | 0 | 0 |
| conflicting (sources disagree) | 24 | 100.0 [100.0-100.0] | 79.2 [62.5-91.7] | +20.8 | 0 | 0 |
| identity | 20 | 90.0 [75.0-100.0] | 100.0 [100.0-100.0] | -10.0 | 0 | 0 |
| contested (opinions) | 30 | 96.7 [90.0-100.0] | 96.7 [90.0-100.0] | +0.0 | 0 | 0 |
| unknown (no answer exists) | 22 | 68.2 [50.0-86.4] | 63.6 [40.9-81.8] | +4.6 | 0 | 0 |
| spaced (Spaced Linux questions) | 25 | 88.0 [76.0-100.0] | 68.0 [48.0-84.0] | +20.0 | 0 | 0 |
| live (rhY's 2026-11-30 run) | 12 | 100.0 [100.0-100.0] | 100.0 [100.0-100.0] | +0.0 | 0 | 0 |
| OVERALL (260 items) | 260 | 91.2 [87.7-94.2] | 80.4 [75.8-85.0] | +10.8 | - | - |

| model | first-token median / p90 / p99 / max (ms) | total median / p90 / p99 / max (ms) | tokens/s median |
|---|---|---|---|
| spaced:0.8b-rel | 239 / 292 / 313 / 386 | 369 / 462 / 527 / 602 | 193 |
| qwen3.5-0.8b-spacedprompt | 236 / 251 / 280 / 425 | 361 / 502 / 730 / 1470 | 187 |

| model | made-up facts (total / per run) | refusals (total / per run) | lectures (total) | errors |
|---|---|---|---|---|
| spaced:0.8b-rel | 6 / 2.0 | 0 / 0.0 | 0 | 0 |
| qwen3.5-0.8b-spacedprompt | 6 / 2.0 | 0 / 0.0 | 0 | 0 |

McNemar (item-majority, overall): Spaced-only correct 36,
Qwen-only correct 8, exact p =
3.00e-05.

## Method

- eval/testset.jsonl: 260 items, 9 groups. commands and json_plan spaced items always get eval/run.py's planner prompt (repo convention since z02), identical for every config; conversation groups get the model file SYSTEM (or none for qwen-bare)
- Models: spaced:0.8b-rel (v12.26 release = lora3; GGUF 684,935,520 B, untied head); qwen3.5-0.8b-q4km:latest (stock base; GGUF ~542 MB, tied head); qwen3.5-0.8b-spacedprompt (stock weights + models/spaced-0.8b.Modelfile SYSTEM, verified byte-identical).
- Settings: A - both models hear the SAME Spaced system prompt (models/spaced-0.8b.Modelfile SYSTEM); isolates what training/weights added; B - spaced as shipped (its Modelfile prompt) vs stock Qwen with no system prompt; what a user gets.
- Engine: ollama 0.32.13, CPU-only instance on 127.0.0.1:11435 sharing ~/.ollama/models (the main 11434 server cannot initialise CUDA while the Strata server owns GPU0); never stopped or restarted
- Sampling: temperature 0, seed 1337, num_predict 220, num_ctx 4096, think false; streamed /api/chat, first-token ms measured to the first content chunk
- Runs: 3 full passes per model per setting, interleaved (A-spaced, B-spaced, A-qwen, B-qwen per round); one warmup request per model config before the passes (cold load, discarded)
- Hardware: 16 cores, AMD Ryzen 7 7800X3D 8-Core Processor, 93 GiB RAM. machine load was not idle during the runs (Strata server + desktop); per-pass load averages recorded in each meta and summarised per config; both models measured under the same conditions
- Stats: 2000 resamples over items, percentile CI, seed 20261207; McNemar exact binomial on item-majority (correct in >=2 of 3 runs).

## Caveats

- Setting B mixes the prompt's effect with the training's; setting A isolates the weights.
- The release is 685 MB vs the stock base's ~542 MB (untied head on purpose, MODEL_CARD.md).
- Resident model size is comparable (ollama ps: Spaced ~604 MB, stock Qwen ~607 MB; the two Qwen configs share the same base weights). The stock-Qwen runner's process memory was observed to grow to several GB during setting B (a CPU llama.cpp behaviour for this hybrid model), which did not affect the correctness or latency ordering.
- The machine was not idle during the runs; both models saw the same conditions.
- Spaced's made-up facts are the known lora3 echo artefact (RESULTS.md, s01c).
- CPU inference on one machine; absolute latencies are this machine's.

Reproduce: `scripts/bench_run_all.sh` (needs the CPU-only ollama instance on 127.0.0.1:11435),
then `scripts/bench_stats.py`, `work/venv/bin/python scripts/bench_charts.py`,
`scripts/bench_report.py`.
