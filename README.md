# spaced-0.8b

Planning and tooling for **Spaced:0.8b**, the small language model for Voxa and Spaced Linux,
built on **Qwen3.5-0.8B** (on this machine in Ollama as `qwen3.5-0.8b-q4km:latest`; the plan was
written for a 0.5B base and `qwen2.5:0.5b` is still the model shipping in Voxa today).
See [plan.md](plan.md). Nothing is trained or released yet.


Definitely going to use this:  https://github.com/jcpsimmons/abliteration-walkthrough

Then we will do some training based on qwen flash next, claude, and chatgpt.

## spaced:0.8b-facts - Voxa's default brain

`spaced:0.8b-facts` is the default brain for every Voxa install, and the model the Voxa
accuracy work targets. It is the v12.26 release weights (`spaced-0.8b-12.26-Q4_K_M.gguf`,
unchanged) plus the facts system prompt and sampling in
[models/spaced-0.8b-facts.Modelfile](models/spaced-0.8b-facts.Modelfile) (num_ctx 8192,
num_predict 160, temperature 0.2, top_p 0.9).

Ollama (0.32 or newer; 0.24 cannot load Qwen3.5 GGUFs):

```sh
curl -LO https://github.com/crhy/spaced-0.8b/releases/download/v12.26/spaced-0.8b-12.26-Q4_K_M.gguf
curl -LO https://github.com/crhy/spaced-0.8b/releases/download/v12.26/spaced-0.8b-facts.Modelfile
curl -LO https://github.com/crhy/spaced-0.8b/releases/download/v12.26/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
ollama create spaced:0.8b-facts -f spaced-0.8b-facts.Modelfile
```

llama.cpp: use `spaced-0.8b-facts.gguf` from the same release: the same weights, with the facts
prompt as the chat template's default system message.

## The spaced:0.8b model file (Stage 0)

`models/spaced-0.8b.Modelfile` builds the `spaced:0.8b` model on this machine:

```sh
ollama create spaced:0.8b -f models/spaced-0.8b.Modelfile
```

It is the qwen3.5-0.8b-q4km base weights plus the Voxa system prompt (identity,
lookup-first with the source named, "don't know" over guessing, no refusals and
no lectures), worked examples inside that prompt, low temperature (0.2), a hard
reply cap (`num_predict 160`) and engine-default penalties. No training, no
weight changes. It scores 83.1% right behaviour vs 73.8% for the base on
`eval/testset.jsonl`, with 19 -> 2 made-up facts and no slower median latency
(eval/RESULTS.md).

Notes for packaging: ollama 0.32 uses the GGUF chat template and ignores the
Modelfile `TEMPLATE` line for `/api/chat`; a request-level system message
overrides the Modelfile `SYSTEM`; a newline `STOP` sequence and Modelfile
`MESSAGE` example turns are rejected by this ollama version, so the reply cap is
`num_predict` and the examples sit inside the `SYSTEM` text.
## factbase - how to use it offline

A personal fact memory rhY runs by hand, with **no Strata and no Claude**:
CPU + Ollama only, plain Python stdlib. Facts live in `~/factbase/facts.db`,
never in the weights (LMLM idea, arXiv:2505.15962 - see
[docs/factbase-research.md](docs/factbase-research.md)). Drop `.txt`/`.md`
into `~/factbase/inbox/`, then five commands:

1. `factbase ingest` - extracts facts from everything in the inbox, moves the
   files to `~/factbase/done/<date>/`, and prints a contradiction log: a new
   value for a single-valued relation (born_in, lives_in, capital_of,
   prefers, works_at, based_on, nationality) replaces the old row (old row
   goes to a `history` table); "X is not Y"/"quit Y" delete the matching row.
2. `factbase ask "where was Marie Curie born?"` - fuzzy (aliases + synonyms)
   lookup; prints the stored value and its source file.
3. `factbase list [entity]` - show rows; `factbase forget <id|entity rel>`
   deletes one.
4. `factbase export facts.jsonl` - dump the DB.
5. `factbase ingest --llm` - same but also asks the Ollama annotator
   (qwen3.5-0.8b-q4km) for what the rules missed. It adds coverage but the
   0.8B model adds wrong rows too (measured precision 0.899 vs 1.000 on the
   gold set), so the default is rules only.

Example session:

```
$ echo 'Marie Curie was born in Warsaw.' > ~/factbase/inbox/curie.txt
$ echo 'Marie Curie was born in Paris.' > ~/factbase/inbox/curie2.txt
$ factbase ingest
ingested curie.txt: 0 contradiction(s)
ingested curie2.txt: 1 contradiction(s)
  replaced marie curie born_in: Warsaw  ->  Paris  [curie2.txt:1]
$ factbase ask "where was Marie Curie born?"
Marie Curie born_in = Paris   [curie2.txt:1 conf 0.9]
```

Tests and the gold-set gate: `./scripts/factbase_gate.sh`.
Voxa gets these facts before answering via
[docs/factbase-voxa.md](docs/factbase-voxa.md).

## Licence

The project's scripts and texts are rhY License 1.0
([LICENSE](LICENSE)), with a GPL-3.0-or-later fallback. The model weights and
anything derived from Qwen3.5-0.8B keep the Apache-2.0 licence of the base model
(see [models/NOTICE](models/NOTICE) and [models/MODEL_CARD.md](models/MODEL_CARD.md));
the Spaced licence covers only our own work.

