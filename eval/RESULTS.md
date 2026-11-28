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
