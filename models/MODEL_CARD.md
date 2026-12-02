# spaced:0.8b 12.26

The small language model for Voxa (the Spaced Linux voice assistant) and for
Spaced Linux generally: short spoken answers, lookup-first, no refusals and no
lectures. This is the first release built from a fine-tuned checkpoint; the
files are `spaced-0.8b-12.26-Q4_K_M.gguf` and `spaced-0.8b-12.26-Q8_0.gguf`.

## Base and licence

| | |
|---|---|
| base model | Qwen3.5-0.8B (`general.name` = Qwen3.5-0.8B; on the build machine as `qwen3.5-0.8b-q4km:latest`) |
| licence | Apache-2.0. Checked in the base checkpoint's own `LICENSE` file (202-line plain Apache-2.0 text, no additional-use clauses), shipped as `NOTICE` |
| training base | the abliterated variant of that base (`b-all-a1.0-mlp`: the refusal-direction edit applied to `embed_tokens` and the MLPs, `work/variants/b-all-a1.0-mlp`), after the method and tooling of [jcpsimmons/abliteration-walkthrough](https://github.com/jcpsimmons/abliteration-walkthrough) (MIT, Dr. Josh C. Simmons) |
| quantisation | llama.cpp b10380 (`work/llama.cpp.hist`), `llama-quantize` |

## Why the file is 685 MB and not 542 MB (untied head)

The base GGUF is 541,903,648 bytes; ours is 684,935,520 bytes - 143 MB larger,
with one more tensor (336 vs 335). That is not overhead and not a packaging
mistake: **our checkpoints are untied on purpose, and shipping them tied would
change the model's answers.**

The abliteration step that made the training base rewrote `embed_tokens` in
place and left a separate, un-edited copy of the original embedding as
`lm_head.weight`. The LoRA never trained either matrix, so the merged checkpoint
carries two different embedding matrices:

| matrix | value | GGUF tensor | size in Q4_K_M |
|---|---|---|---|
| `embed_tokens` | the *edited*, trained input embedding | `token_embd.weight` (Q4_K) | 136.41 MiB |
| `lm_head` | the *original*, un-edited Qwen embedding | `output.weight` (Q6_K) | 198.93 MiB |

Measured on `work/merged-lora3` (task s01e, `work/retie_check.py`): the two
matrices differ by **max 0.01554, mean 3.6e-4 per element, in 248296 of 248320
vocabulary rows**. Re-tying the release to the trained embedding would feed the
model an output head it was never evaluated with, and answers would move exactly
where the ablation edit moved the logits. So we ship the two matrices separately
and pay 143 MB for it. The base model is tied, so it stores one Q6_K embedding
(198.93 MiB) used for both sides; ours stores Q4_K + Q6_K.

## Training summary

One LoRA merge, no further training for this release (recipe and measurements in
`eval/RESULTS.md` and `tasks/notes-s01c-*.md` on the fleet):

- data: `work/train3.jsonl`, 3348 rows - `work/train2-s01.jsonl` corrected by
  `scripts/make_train3.py` (unknown group rebuilt to the eval's don't-know +
  offer checks, 5 golds repaired, dedup against the eval: 0 exact, 0 near-dupe).
- LoRA rank 16 on attention + MLP of all layers (372 adapter tensors, no
  `embed`/`lm_head`), CPU only, 2 epochs, lr 2e-5, `--merge`.
- merged -> GGUF f16 -> `llama-quantize` Q4_K_M and Q8_0, loaded with the
  Stage-0 Voxa prompt (`models/spaced-0.8b.Modelfile`: identity, lookup-first
  with the source named, don't-know over guessing, no refusals, temperature 0.2,
  `num_predict 160`).

## Evaluation (260 items, `eval/testset.jsonl`, 2026-12-01, Modelfile prompt)

| model | overall | unknown | live | lookup | commands | spaced | canned | refusals | made-up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base (qwen3.5-0.8b-q4km) | 73.8 | 36.4 | - | - | - | - | - | 0 | 19 |
| spaced:0.8b (Stage 0, prompt only) | 83.1 | 68.2 | - | - | 60.0 | 68.0 | - | 0 | 2 |
| spaced:0.8b-lora (z06) | 89.2 | 40.9 | 83.3 | 93.5 | 77.8 | 84.0 | 26.5% | 0 | 0 |
| **spaced:0.8b-lora3 = this release** | **91.2** | **68.2** | **100.0** | 95.7 | **82.2** | 88.0 | **4.6%** | **0** | **2** |
| spaced:0.8b-lora4 (not released) | 91.9 | 90.9 | 100.0 | 100.0 | 66.7 | 88.0 | 16.5% | 0 | 0 |

**This release is `spaced:0.8b-lora3`.** The newer lora4 checkpoint scores higher
on `unknown` (90.9) but its **commands score is 66.7**, below the 80.0 floor the
project holds the command path to, and Voxa's main job is getting commands
right; lora3 (commands **82.2**, made-up **2**) is the one that ships.
`made-up` 2 is the known lora3 defect: it repeats the question inside its own
offer to look things up ("I'll look that up: what does 'defenestration' mean."),
which the eval counts as an invented fact. Median latency 0.26 s/item.

## Intended use

- **Voxa**, the Spaced Linux voice assistant: system commands
  (`open_app`, `update_system`, `system_volume`, ... in the planner's JSON plan
  form), spoken answers when text is given, and an honest "I'll look that up"
  when it has no record. Voice output means answers are read aloud, so they are
  short and lists are forbidden by prompt.
- **Knowledge is retrieved, not trained** (plan.md section 3): this file
  releases no factual knowledge into the weights. The `spaced-facts-12.26.db`
  factbase (same release, `scripts/factbase`, `factbase/voxa_adapter.py`) puts
  the user's own facts in front of the model as context, quoting the source.
- No use as an authority on current events, prices, weather, scores or anything
  else time-sensitive: the prompt forbids it and the eval checks it.

## Release

`spaced-0.8b-12.26-Q4_K_M.gguf` (684,935,520 B), `spaced-0.8b-12.26-Q8_0.gguf`
(1,103,763,808 B), `spaced-facts-12.26.db`, `SHA256SUMS`, torrents with the
GitHub release as web seed. Build the model file with
`ollama create spaced:0.8b-rel -f models/spaced-0.8b.Modelfile`.
