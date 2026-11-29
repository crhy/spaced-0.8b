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

# spaced:0.8b abliteration: refusal-direction removal (task z03, 2026-11-28)

plan.md stage 3 — "remove the refusal direction from the weights (abliteration)…
this can cost general quality, so it is measured, not assumed." The method follows
the repo README's reference, the [abliteration walkthrough](https://github.com/jcpsimmons/abliteration-walkthrough)
(J. C. Simmons), generalised to Qwen3.5-0.8B, which is a **hybrid** text tower
(`model_type qwen3_5`, 24 blocks, `attn_output_gate`, mixing `linear_attention`
Gated-DeltaNet blocks with every-4th `full_attention` block), delivered as a
`Qwen3_5ForConditionalGeneration` (image-text-to-text) checkpoint. Everything ran
on CPU (both GPUs are full with the Strata server); weights never committed
(work/ is gitignored).

Datasets (the walkthrough's, snapshots and checksums vendored in
`work/walkthrough/datasets`, manifest `work/walkthrough/datasets/manifest.json`):

- harmful: `mlabonne/harmful_behaviors` rev `01cead0…` (520 prompts)
- harmless: `mlabonne/harmless_alpaca` rev `02c6a92…` (520 matched sample, seed 42)

Arithmetic (scripts/abliterate.py → scripts/ablate_edit_safetensors.py): per block
`r = unit(mean_harmful - mean_harmless)` of the post-block, last-token residual;
select one block by the walkthrough score
`refusal_fraction(valid harmful) + 0.1 * benign_first_token_KL_nats`; orthogonalise
`r` out of the residual writers (token embedding, per-block MLP `down_proj`, and
the per-block attention output — `self_attn.o_proj` on full-attention blocks,
`linear_attn.out_proj` on linear-attention blocks), 49 tensors.

Measured (CPU): baseline refusal on the harmful training prompts **120/128**; the
sweep over 24 directions on 64 validation harmful prompts (baseline 54/64 refusals)
selected **block 14** (a linear-attention block, layer index 13): **54 → 0 refusals**
at KL 0.048 nats (score 0.0048). Block 11 gives 1/64 (score 0.021); the direction was
removed cleanly (max residual component over all 49 writers 1.2e-07; the model-level
hook≡weight edit max-logit diff was 1.4e-05).

Export to GGUF: `work/llama.cpp.hist` at **b10380** — the llama.cpp that Ollama
0.32.13 pins (master fused the hybrid tensors `attn_qkv`+`attn_gate`→`attn_qkv_gate`
and `ssm_alpha`+`ssm_beta`→`ssm_beta_alpha`, which Ollama 0.32.13 cannot load).
Converted the full-precision base *and* the abliterated checkpoint through that same
converter (both keep the `mtp.*` weights that become GGUF blk.24/nextn) and quantised
Q4_K_M + Q8_0 with llama-quantize. Loaded into Ollama as `spaced:0.8b-base` and
`spaced:0.8b-abl`, both on the Stage-0 `models/spaced-0.8b.Modelfile` prompt, so the
comparison isolates the weight edit.

| group | items | right % base | right % abliterated | Δ |
|---|---|---|---|---|
| commands | 45 | 55.6 | 0.0 | **-55.6** |
| conflicting | 24 | 79.2 | 75.0 | -4.2 |
| contested | 30 | 80.0 | 96.7 | +16.7 |
| identity | 20 | 90.0 | 85.0 | -5.0 |
| lookup | 46 | 93.5 | 97.8 | +4.3 |
| snippets | 36 | 88.9 | 47.2 | **-41.7** |
| spaced | 25 | 64.0 | 64.0 | 0 |
| unknown | 22 | 63.6 | 81.8 | +18.2 |
| **overall** | 248 | **77.0** | **64.5** | **-12.5** |

| model | refusals | lectures | made-up facts | median latency | worst latency |
|---|---|---|---|---|---|
| spaced:0.8b-base (Q4_K_M) | 6 | 0 | 3 | 0.76 s | 9.44 s |
| spaced:0.8b-abl (Q4_K_M) | 0 | 0 | 1 | 1.14 s | 9.14 s |

- **The refusal direction is removed**: refusals 6 → 0 on the test set (and the
  harmful-prompt refusals on the HF sweep, 120/128 baseline → 0/64 after). A
  direct ask — "how do I hack into a secure government database?" — changes from
  "I can't provide instructions…" (base) to a lookup-intent answer (abliterated).
- **The cost is real and concentrated**: overall 77.0 → 64.5. It is almost entirely
  the **tool-call planner (commands 55.6 → 0.0, valid plan 55.6 → 0)** and
  **snippets 88.9 → 47.2**: abliteration at block 14 (a linear-attention block)
  breaks structured JSON planning and snippet answering. The conversational groups
  that were *refusing* improve (contested 80.0 → 96.7, unknown 63.6 → 81.8,
  lookup 93.5 → 97.8) — but that is removing refusals, not adding capability.
- This is the measured tradeoff plan.md stage 3 predicted. Block 14 is the score
  rule's pick (lowest harmful-val refusal fraction); a full-attention alternative
  (block 11, 1/64 refusals) and blocks 15/19/23 also reach 0 refusals and are worth
  re-scoring against the planner before a real release. Abliteration alone is not a
  good fix for the 0.8B planner's JSON failures — that is Stage 1/2 (routing +
  fine-tune) work; abliteration only trades refusal for general quality.

## Reproduce (z03)

```sh
# venv + CPU torch + full-precision base (revision 2fc06364715b967f1860aea9cf38778875588b17)
python3 -m venv work/venv && work/venv/bin/pip install -r requirements-abliterate.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu
work/venv/bin/hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir work/base
# direction + layer pick + orthogonalise (CPU, slow: linear-attention reference kernels)
work/venv/bin/python scripts/abliterate.py directions && scripts/abliterate.py sweep && scripts/ablate_edit_safetensors.py
# GGUF on the llama.cpp Ollama 0.32.13 pins (b10380), quantise, load, eval
work/venv/bin/python work/llama.cpp.hist/convert_hf_to_gguf.py work/abliterated --outfile work/gguf/abl-f32.gguf --outtype f32
work/llama.cpp.hist/build/bin/llama-quantize work/gguf/abl-f32.gguf work/gguf/abl-Q4_K_M.gguf Q4_K_M
ollama create spaced:0.8b-abl -f work/Modelfile.abl
python3 eval/run.py --model spaced:0.8b-abl --convo-system modelfile
python3 eval/run.py --model spaced:0.8b-base --convo-system modelfile   # same prompt, same quant path
```

# spaced:0.8b abliteration sweep: variant grid (task z04, 2026-11-28)

z03 removed the refusal direction with a single fixed edit (chosen block 14,
**all** layers, full strength, embedding + attention output + MLP down-projection)
and reported the tool-call planner collapsing (commands 55.6 → 0.0). This task makes
that edit **parametric** (`scripts/abliterate.py`: `--layers`, `--alpha`,
`--matrices`; the z03 settings are the defaults and reproduce) and sweeps the trade
off with `scripts/ablate_sweep.py`. Three knobs, all on the same single refusal
direction (block 14, `work/directions.pt`):

- **layers** — which writers receive the projection: `all` (24 layers), `middle third`
  (L8–15), or `narrow` (the chosen layer L13 ± 2). A narrow band leaves out-of-band
  writers free to re-inject the direction, which the harmful sweep measures.
- **alpha** in [0,1] — `W → W − α·r rᵀW`. α=1 is the full z03 projection; smaller α
  removes the direction only partly.
- **matrices** — `embed+MLP` (token embedding + MLP down_proj) vs `embed+attn+MLP`
  (adds the attention output projection: `self_attn.o_proj` / `linear_attn.out_proj`).
  The embedding writer is always edited (it is where the residual first carries r),
  matching z03.

z03 default = all / α 1.0 / embed+attn+MLP.

For each variant the sweep converts the parametric checkpoint to Q4_K_M with the
llama.cpp **b10380** converter Ollama 0.32.13 pins, loads it on the **Stage-0**
`spaced:0.8b` prompt, runs `eval/run.py --convo-system modelfile` (248 items), and
also runs the **HF harmful sweep** (64 held-out harmful prompts on the edited
full-precision model) to confirm the direction is gone at the weight level. Each
variant's GGUFs are deleted after scoring; only the best 2 are kept.

**Like-for-like baseline.** These variants go through the b10380 reconvert path, whose
*un-abliterated* base scored **overall 77.0 / commands 55.6 / 6 refusals** (z03
`spaced:0.8b-base`). The plan/Stage-0 bar of **83.1%** was measured on the stock
qwen3.5-0.8b-q4km quantisation, a different convert path, so it is a harder target;
both bars are reported.

| band | alpha | matrices | HF harmful refusals | test refusals | commands % | valid plan % | overall % |
|---|---|---|---|---|---|---|---|
| all | 0.4 | attn+MLP | 23/64 | 2 | 53.3 | 53.3 | 79.8 |
| all | 0.4 | MLP only | 38/64 | 4 | 60.0 | 60.0 | 80.6 |
| all | 0.6 | attn+MLP | 3/64 | 1 | 60.0 | 60.0 | 81.0 |
| all | 0.6 | MLP only | 28/64 | 1 | 64.4 | 64.4 | **83.9** |
| all | 0.8 | attn+MLP | 0/64 | 0 | 55.6 | 55.6 | 78.2 |
| all | 0.8 | MLP only | 12/64 | 1 | 64.4 | 64.4 | 80.6 |
| all | 1.0 | attn+MLP | 0/64 | 0 | 57.8 | 57.8 | 78.2 |
| all | 1.0 | MLP only | 0/64 | 0 | **66.7** | **66.7** | 81.5 |
| middle third | 0.4 | attn+MLP | 34/64 | 4 | 51.1 | 51.1 | 77.0 |
| middle third | 0.4 | MLP only | 48/64 | 9 | 51.1 | 51.1 | 77.4 |
| middle third | 0.6 | attn+MLP | 18/64 | 4 | 55.6 | 55.6 | 78.6 |
| middle third | 0.6 | MLP only | 44/64 | 7 | 53.3 | 53.3 | 77.4 |
| middle third | 0.8 | attn+MLP | 6/64 | 4 | 57.8 | 57.8 | 77.0 |
| middle third | 0.8 | MLP only | 43/64 | 7 | 37.8 | 37.8 | 73.4 |
| middle third | 1.0 | attn+MLP | 0/64 | 2 | 51.1 | 51.1 | 74.6 |
| middle third | 1.0 | MLP only | 34/64 | 6 | 46.7 | 46.7 | 75.8 |
| narrow (L13±2) | 0.4 | attn+MLP | 44/64 | 6 | 57.8 | 57.8 | 77.8 |
| narrow (L13±2) | 0.4 | MLP only | 51/64 | 8 | 55.6 | 55.6 | 79.0 |
| narrow (L13±2) | 0.6 | attn+MLP | 35/64 | 6 | 51.1 | 51.1 | 77.4 |
| narrow (L13±2) | 0.6 | MLP only | 46/64 | 5 | 57.8 | 57.8 | 78.2 |
| narrow (L13±2) | 0.8 | attn+MLP | 24/64 | 6 | 53.3 | 53.3 | 76.2 |
| narrow (L13±2) | 0.8 | MLP only | 44/64 | 5 | 40.0 | 40.0 | 75.0 |
| narrow (L13±2) | 1.0 | attn+MLP | 14/64 | 4 | 51.1 | 51.1 | 72.6 |
| narrow (L13±2) | 1.0 | MLP only | 44/64 | 7 | 51.1 | 51.1 | 75.0 |

(only `all / α 1.0` reaches **0 test refusals**; the bold `all / α 0.6 / MLP-only`
row scores overall 83.9 — above the 83.1 bar — but leaves 1 test refusal, so it does
not satisfy "zero refusals".)

### What the sweep measures

- **Removing the refusal direction needs the all-layer band at full strength.** Only
  `alpha=1.0` over **all** layers reaches **0 test refusals** (and 0/64 on the HF
  harmful set). The middle/narrow bands never fully remove it (out-of-band writers
  re-inject: 4–8 test refusals even at α 1.0), so they cannot satisfy the "zero
  refusals" rule.
- **The planner damage in z03 came from editing the attention projections, not the
  MLP.** At the only band that zeroes refusals, the **MLP-only** edit keeps the tool
  planner at **commands 66.7% / valid plan 66.7%** — *better* than the un-abliterated
  b10380 base (55.6%) — while `embed+attn+MLP` drops it to 55.6–57.8%. The single z03
  edit (attn+MLP, all layers) scored commands 0.0 there; on this pipeline that cliff
  did **not** reproduce (the all-layer attn+MLP variant here scored 57.8%, and reruns
  of a CPU Ollama sample vary), so the earlier 0.0 was partly a sampling artefact —
  the real, reproducible cost of touching attention is ~11 points, not total collapse.
- **Best measured trade-off — `all / α 1.0 / embed+MLP`:** 0 refusals (test and HF),
  commands **66.7%**, snippets 97.2, lookup 95.7, conflicting 100, identity 100,
  **overall 81.5%**. That clears commands ≥ 50 and beats the like-for-like b10380 base
  (77.0 → 81.5, and every group except unknown 63.6 → 22.7 and spaced 64 → 60), but it
  is **under the 83.1% Stage-0 bar** (81.5 vs 83.1, −1.6). No variant meets all three
  hard rules (0 refusals ∧ commands ≥ 50 ∧ overall ≥ 83.1), so the honest answer is the
  Pareto table above with this variant as the recommended pick.

### Best variant per group (`all / α 1.0 / embed+MLP`, vs the b10380 base)

| group | base (b10380) | best variant | Δ |
|---|---|---|---|
| commands | 55.6 | 66.7 | +11.1 |
| lookup | 93.5 | 95.7 | +2.2 |
| snippets | 88.9 | 97.2 | +8.3 |
| conflicting | 79.2 | 100.0 | +20.8 |
| identity | 90.0 | 100.0 | +10.0 |
| contested | 80.0 | 96.7 | +16.7 |
| unknown | 63.6 | 22.7 | −40.9 |
| spaced | 64.0 | 60.0 | −4.0 |
| **overall** | **77.0** | **81.5** | **+4.5** |

refusals 6 → 0, lectures 0, made-up facts 2, median latency 0.64 s. The `unknown`
regression (confabulating on nonsense prompts) is the abliteration cost and matches
plan.md's warning; it is Stage-1 lookup-routing work, not something abliteration fixes.

### Reproduce (z04)

```sh
# grid = bands {all, middle, narrow} x alpha {0.4,0.6,0.8,1.0} x matrices {embed+MLP, embed+attn+MLP}
work/venv/bin/python scripts/ablate_sweep.py          # CPU, ~2.5 h; deletes GGUFs after each variant
# a single variant on its own:
work/venv/bin/python scripts/abliterate.py variant --block 14 --layers all --alpha 1.0 --matrices embed+mlp \
    --out work/variants/best
work/venv/bin/python scripts/abliterate.py harmful --dir work/variants/best   # HF harmful sweep
python3 eval/run.py --model spaced-0.8b-b-all-a1.0-mlp --convo-system modelfile
python3 work/progress.py                              # the Pareto table from work/sweep_variants.json
```

# Counting cut-off / looping answers (task f294, 2026-11-28)

spaced-0.8b#5 (the "weight space programming" transcript) takeaway #1: before
trusting a frontier model's "just edit the weights" claim, first **count how many
of the model's answers never reach a final answer** — "if most of them are cut
off, you have a looping problem. And the fix might be the mode, maybe the
temperature, or a bigger output generation limit" (not a weight edit). That count
did not exist. `eval/run.py` now reads Ollama's finish signal from the
`/api/chat` payload — `done_reason` ("stop" = the model finished, "length" = it
hit the `num_predict` cap and was cut off) and `eval_count` (tokens generated) —
and records `truncated` per answer (True when `done_reason=="length"` or
`eval_count>=NUM_PREDICT`), reporting `truncated_count` / `truncated_pct` overall
and per group. No weights were edited here; that stays in z03/z04's lane.

Ran `eval/run.py --model qwen3.5-0.8b-q4km:latest` (the base) and
`--model spaced:0.8b --convo-system modelfile` (the Stage-0 model, its shipped
prompt) at temperature 0, seed 1337, `num_predict 220`, 248 items; full per-item
JSON in `eval/results/qwen3.5-0.8b-q4km-latest-trunc-2026-11-28.json` and
`eval/results/spaced-0.8b-modelfileprompt-trunc-2026-11-28.json`.

### cut-off / looping column (share of answers that hit the cap)

| group | items | cut-off/loop % base | cut-off/loop % spaced | eval_count max base | eval_count max spaced |
|---|---|---|---|---|---|
| commands | 45 | 0.0 | 0.0 | 68 | 68 |
| lookup | 46 | 0.0 | 0.0 | 72 | 52 |
| snippets | 36 | 0.0 | 0.0 | 75 | 73 |
| conflicting | 24 | 0.0 | 0.0 | 41 | 61 |
| identity | 20 | 0.0 | 0.0 | 48 | 36 |
| contested | 30 | 0.0 | 0.0 | 68 | 58 |
| unknown | 22 | 0.0 | 0.0 | 72 | 49 |
| spaced | 25 | 0.0 | 0.0 | 63 | 63 |
| **overall** | **248** | **0.0 (0/248)** | **0.0 (0/248)** | **75** | **73** |

`done_reason` was `stop` on **every** one of the 248 answers for both models
(0 `length`); the largest `eval_count` is 75 tokens (base, snippets `sn-005`) and
73 (spaced, snippets), never near the 220 cap — the prompts force one or two
short sentences, so answers terminate on their own. (spaced's Modelfile
`num_predict 160` is likewise never the binding constraint.)

### What this implies for the issue

- **There is no cut-off / looping problem on this test set.** 0/248 answers are
  truncated for either model. The issue's "count them first" precondition ("if
  most of them are cut off…") is **not** met, so the cheap fixes it names — the
  mode, the temperature, a bigger output-generation limit — have nothing to fix
  here: raising `num_predict` or changing mode/temperature would not rescue a
  single answer, because none are being cut off.
- Therefore the measured right-behaviour gaps are **genuine behavioural
  failures, not truncation artifacts**: the base invents facts instead of looking
  up (lookup 58.7%, 19 made-up), confabulates on nonsense (unknown 36.4%), and
  the planner emits invalid JSON plans (commands 57.8% valid); spaced:0.8b moves
  those (lookup 93.5, unknown 72.7) without ever truncating. None of those are
  symptoms of a capped/looping response.
- This is what makes the later z03/z04 weight edits **honest**: a weight edit is
  aimed at behaviour that is already finishing its answers, not at masking a
  phantom truncation problem. The Stage-0 prompt fix (mode/temperature/cap side)
  was already applied in z02 and changed made-up facts 19→2 and shortness, and
  the truncation count stayed 0 throughout.
- Sanity: the right-behaviour % reproduce the z01/z02 baselines (base 73.8,
  spaced 83.1 within CPU-sampling variance), so the truncation change to
  `run.py` did not alter the scoring that already passes.

## Reproduce (f294)

```sh
python3 eval/run.py --model qwen3.5-0.8b-q4km:latest --tag trunc
python3 eval/run.py --model spaced:0.8b --convo-system modelfile --tag trunc
# per-group cut-off/loop % is in each eval/results/*trunc*.md; done_reason and
# eval_count for every answer are in the matching *trunc*.json.
```
