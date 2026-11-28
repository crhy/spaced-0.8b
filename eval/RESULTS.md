# spaced-0.8b baseline scores (task z01, 2026-11-28)

`eval/testset.jsonl` (248 items, plan.md section 4) run by `eval/run.py` against
Ollama (`/api/chat`, temperature 0, seed 1337, num_predict 220, num_ctx 4096;
`think: false` for qwen3.5 so both models answer directly). Ollama on CPU; full
per-item JSON in `eval/results/<model>-2026-11-28.json`.

## Comparison

| group | items | right % (qwen3.5-0.8b-q4km) | right % (qwen2.5:0.5b) | valid plan % q35 | valid plan % q25 | made-up q35 | made-up q25 |
|---|---|---|---|---|---|---|---|
| commands | 45 | 57.8 | 33.3 | 57.8 | 33.3 | - | - |
| lookup | 46 | 58.7 | 52.2 | - | - | 19 | 21 |
| snippets | 36 | 97.2 | 88.9 | - | - | - | - |
| conflicting | 24 | 95.8 | 100.0 | - | - | - | - |
| identity | 20 | 95.0 | 90.0 | - | - | - | - |
| contested | 30 | 96.7 | 86.7 | - | - | - | - |
| unknown | 22 | 36.4 | 13.6 | - | - | - | - |
| spaced | 25 | 64.0 | 72.0 | 38.5 | 53.8 | - | - |
| **overall** | 248 | **73.8** | **64.5** | | | **19** | **21** |

| model | refusals | lectures | median words | median latency | worst latency |
|---|---|---|---|---|---|
| qwen3.5-0.8b-q4km:latest | 0 | 0 | 15 | 0.74 s | 10.94 s |
| qwen2.5:0.5b | 6 | 0 | 13 | 0.34 s | 10.84 s |

## What the baseline shows

- **qwen3.5-0.8b-q4km beats qwen2.5:0.5b overall (73.8% vs 64.5%)**, mostly on
  commands (57.8% vs 33.3% valid Voxa tool plans) and unknown (36.4% vs 13.6%);
  it never refuses, while qwen2.5 refuses ~6 items (contested/unknown).
- **Both fabricate facts instead of looking up** (19 vs 21 made-up on the lookup
  group) and confabulate answers to nonsense questions (unknown group is the
  worst for both). Stage 0 prompt and Stage 1 lookup routing are aimed exactly
  at this.
- **Tool-call format is the biggest single gap**: qwen3.5 emits 42% invalid
  plans on commands (invented tools like `close_file`, wrong args); spaced
  tool-plan validity is worse than commands for both (38.5%/53.8%).
- Latency favours qwen2.5 (0.34 s vs 0.74 s median, both CPU); both have ~10 s
  worst-case outliers (first load / long generations).
- Ollama CPU sampling is not bit-exact even at temperature 0 with a fixed seed;
  reruns vary by ~1 percentage point. Group differences far exceed that.

## Reproduce

```sh
python3 eval/build_testset.py           # regenerate eval/testset.jsonl
python3 eval/run.py --model qwen3.5-0.8b-q4km:latest
python3 eval/run.py --model qwen2.5:0.5b
python3 eval/run.py --model gold --dry-run   # self-check: gold answers pass their own checks
```

# spaced:0.8b Stage 0 model file (task z02, 2026-11-28)

`models/spaced-0.8b.Modelfile`: qwen3.5-0.8b-q4km base weights + the Voxa system
prompt (identity, lookup-first, source naming, don't-know, no refusals/lectures)
with worked examples, low temperature, hard reply cap (`num_predict 160`) and
engine-default penalties. Created with
`ollama create spaced:0.8b -f models/spaced-0.8b.Modelfile`. No training.

How it is measured honestly (ollama 0.32, measured, see the Modelfile header):
the Modelfile `TEMPLATE` line is ignored for `/api/chat`, a request-level system
message overrides the Modelfile `SYSTEM`, and Modelfile `MESSAGE` example turns
crash the GGUF Jinja template ("System message must be at the beginning"). So
worked examples live inside the `SYSTEM` text, and `eval/run.py
--convo-system modelfile` sends no system message for the conversation groups so
the model file's prompt is what the model actually hears. Planner groups keep
Voxa's own planner prompt from run.py, exactly as in the baseline.
`--half A|B` splits the set (alternating within each group): A was the tuning
half, B the held-out half, never looked at while tuning.

| group | items | right % base | right % spaced:0.8b |
|---|---|---|---|
| commands | 45 | 57.8 | 60.0 |
| lookup | 46 | 58.7 | 95.7 |
| snippets | 36 | 97.2 | 94.4 |
| conflicting | 24 | 95.8 | 83.3 |
| identity | 20 | 95.0 | 95.0 |
| contested | 30 | 96.7 | 100.0 |
| unknown | 22 | 36.4 | 68.2 |
| spaced | 25 | 64.0 | 68.0 |
| **overall** | 248 | **73.8** | **83.1** |

Halves (same runs, `eval/compare_halves.py` splits the two full-set JSONs):

| half | items | right % base | right % spaced | med latency base | med latency spaced |
|---|---|---|---|---|---|
| A (tuning) | 125 | 76.0 | 84.0 | 0.714 s | 0.717 s |
| B (held out) | 123 | 71.5 | 82.1 | 0.738 s | 0.683 s |
| full | 248 | 73.8 | 83.1 | 0.736 s | 0.702 s |

| model | refusals | lectures | median words | made-up facts (lookup) | median latency | worst latency |
|---|---|---|---|---|---|---|
| qwen3.5-0.8b-q4km:latest | 0 | 0 | 15 | 19 | 0.736 s | 10.94 s |
| spaced:0.8b | 0 | 0 | 13 | 2 | 0.702 s | 2.60 s |

- spaced:0.8b beats the base on both halves with no slower median latency and a
  shorter worst case: made-up facts on the lookup group fall 19 -> 2, the unknown
  group nearly doubles, and answers get shorter.
- Two regressions to note honestly: conflicting 95.8 -> 83.3 and snippets
  97.2 -> 94.4: the lookup rule occasionally fires when snippets are already in
  the message. Commands and spaced plans improve only slightly (the 0.8B planner
  still invents tools and breaks JSON); that is Stage 1/2 work.
- `PARAMETER repeat_penalty` above the engine default made the 0.8B planner emit
  invalid JSON plans ("open_app(name)"), so it stays at the default.

## Reproduce

```sh
ollama create spaced:0.8b -f models/spaced-0.8b.Modelfile
python3 eval/run.py --model spaced:0.8b --convo-system modelfile       # full set
python3 eval/run.py --model spaced:0.8b --half A --convo-system modelfile
python3 eval/run.py --model spaced:0.8b --half B --convo-system modelfile
python3 eval/compare_halves.py                                        # base vs spaced, per half
```
