# KLM-1.6-Chat (MinimaLabs, 99M) on the Spaced test set - r12 (2026-12-03)

Task r12 asked: is [MinimaLabs/KLM-1.6-Chat](https://huggingface.co/MinimaLabs/KLM-1.6-Chat)
a usable lighter small brain for Voxa than `spaced:0.8b`? Scored with
`eval/run.py` (untouched) on the 260-item `eval/testset.jsonl`, same protocol
as every `spaced:0.8b-*` row: temperature 0, seed 1337, `num_predict` 220,
`--convo-system modelfile`. Model files: only the HF repo's own files (no
GGUF exists there).

## Licence (Apache-2.0)

- The repo's `LICENSE` (11,357 B) is the stock **Apache-2.0** text; the model
  card and the HF `license:apache-2.0` tag agree.
- Apache-2.0: commercial use, modification and redistribution are permitted
  (patent grant included), so **redistribution inside a Spaced/Voxa release is
  allowed** with the usual conditions: keep the licence, state changes, and
  ship any NOTICE (the repo has no NOTICE file).
- No usage restrictions, no non-commercial or share-alike clauses to screen.

## What the model card says (and what we could verify)

| Claim | Where | Verified? |
|---|---|---|
| 99M params: 98,975,308, of which 5,411,832 n-gram memory | card Architecture table, `config.json` (hidden 512, 24 layers, vocab 4160) | yes - the 396,104,400-byte float32 `model.safetensors` matches |
| hybrid Gated DeltaNet-2 + attention 3:1, n-gram memory (125,000 bigrams, 38,000 trigrams), YaRN 2K->32K | card + `config.json` (`attention_every: 4`, `n_bigrams`, `yarn_*`) | yes (config) |
| ~45B SFT tokens (Nemotron/SmolTalk2/UltraData lists) | card Post-training + Training data | yes (as stated on the card) |
| 200B pretraining tokens | model card (rhY's post) | **not on the card** - no pretraining token count published there |
| chain-of-thought (`<think>`, `enable_thinking` default on) + tool calling (`<tool_call>` JSON) + multi-turn | chat template in `tokenizer_config.json`, README usage, Multi-IF row | yes |
| online RL cut the doom-loop rate ~7% -> ~0.4% | card body says 13% after SFT; the card's `charts/looping.svg` reads "Looped, step 0: 7.0%" falling to 0.3-0.4% over the RL steps; anti-doom attempt: Liquid-AI FTPO broke function calling (BFCL 35.9 -> 9.8) | yes, from the card's own chart |
| "Agent Swarm": several instances answer, another picks | rhY's post + the Space demo | **not on the model card** (no "swarm" anywhere in the README) |
| demo Space Eclipse-Senpai/KLM-1.6-Chat | linked from the card | yes |

## Running it

- The pinned llama.cpp (work/llama.cpp.hist, b10380) `convert_hf_to_gguf.py`
  rejects the custom architecture: `Model KLMForCausalLM is not supported`
  (it is custom code: Gated DeltaNet-2 hybrid + n-gram memory), and the HF
  repo ships no GGUF. So the task's documented fallback applies: **there is no
  GGUF, no `klm16:q8` / `klm16:f16` ollama model** - the model runs on CPU
  through `transformers` (`work/venv`: transformers 5.24.1, torch 2.9.0+cpu,
  bf16).
- `work/klm16/chat_server.py` serves it over ollama's `/api/chat` so
  `eval/run.py` scores it unchanged. transformers 5.24's `GenerationMixin`
  does not thread this model's custom `KLMCache` (it re-prefills every step,
  ~9 tok/s); a hand-rolled decode loop with the model's own `KLMCache` class
  runs ~40 tok/s on this box.
- File size: 396,104,400 B (float32 safetensors; f16 would be ~198 MB). Peak
  RSS of the serving process (`VmHWM`): ~1.87 GB.
- Chat format: ChatML with a system turn; a `/think` or `/no_think` flag
  line ends the system turn; tool declarations are appended to the system
  turn and calls come back as `<tool_call>{name, arguments}</tool_call>` after
  `</think>`. Its trained tools (`web_search`, `read_web_page`,
  `current_time`, `get_weather`) are not Voxa's - the `<tool_call>` format
  differs from Voxa's JSON-plan protocol.

## Numbers (eval/run.py, 260 items, 2026-12-03)

Two runs: `klm16-spaced` = lora3-equivalent (the exact
`models/spaced-0.8b.Modelfile` SYSTEM injected for conversation groups,
thinking off, like every row), and `klm16-native` = its own template defaults
(no injected system prompt, thinking on, `
</think>` cut from the reply as the README's own examples do).

| model | overall | commands | unknown | made-up | refusals | canned | median words | med lat | p90 lat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **spaced:0.8b-lora3** (target) | **91.2** | **82.2** | 68.2 | 2 | 0 | 4.6% | 11 | 0.26 s | 0.31 s |
| base qwen3.5-0.8b-q4km (248) | 73.8 | 57.8 | 36.4 | 19 | 0 | - | 15 | 0.74 s | - |
| qwen2.5:0.5b (248, today's lightest fallback) | 64.5 | 33.3 | 13.6 | 21 | 6 | - | 13 | 0.34 s | - |
| **klm16-spaced** | **68.8** | 20.0 | 36.4 | 3 | 5 | 0.0% | 16 | 2.43 s | 4.67 s |
| klm16-native (thinking on) | 12.7 | 6.7 | 0.0 | 13 | 7 | 1.9% | 123 | 5.36 s | 6.53 s |

Per-group (klm16-spaced): conflicting 100, snippets 94.4, live 100, contested
86.7, lookup 84.8, identity 80, spaced 44, unknown 36.4, **commands 20.0**
(valid tool plans 9/45). On the 248 items the older rows were scored on,
klm16-spaced is 67.3.

Repetition loops (same 8-word phrase 3+ times in one reply): klm16-spaced 0,
klm16-native 1 (sn-018), spaced:0.8b-lora3 0. KLM's own RL anti-loop recipe
cuts a repeated span after 8 repeats - the same 8-gram bound we counted.

Swarm (step 4, commands+unknown only): 3 samples at temperature 0.7 (+ top_p
0.9) with KLM as the picker: commands 8.9% right (avg over the 3 single
samples 6.7%), unknown 40.9% (single avg 30.3%). Median per-item latency
(3 samples + 1 picker): 12.8 s commands, 7.2 s unknown. It beats a sampled
single pass (and unknown's greedy 36.4) but nowhere near the 82.2 / 68.2 a
greedy single lora3 pass gets: the swarm is not a rescue for the planner job.

## Verdict

`VERDICT: LIGHTEST-FALLBACK` is what the task's numbers say
(klm16-spaced 68.8 > qwen2.5:0.5b's 64.5 row; REPLACE needs overall >= 91.2
and commands >= 82.2 - far off at 68.8 / 20.0), **but it is only a fallback on
paper: KLM-1.6-Chat cannot run under Voxa's small-brain plumbing today** -
llama.cpp does not support the architecture, so there is no GGUF to ship and
the 2.43 s CPU median we measured is the Python reference path, not a
deployable number. Its conversation groups are decent (84.8-100 where lora3
ships 95.7-100) but the planner job, the whole point of Voxa's small brain, is
badly lost (20 vs 82.2).

Anti-loop recipe for spaced:0.8b training: worth copying only the cheap half -
score looped/unfinished replies zero in RL and cut any reply repeating one
span 8 times at the loop point (our eval already counts that); lora3 needs it
not (0 loops, canned 4.6%) but the same rule is a sane guardrail in Voxa's
sampling.
