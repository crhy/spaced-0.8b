# spaced-0.8b

Planning and tooling for **Spaced:0.8b**, the small language model for Voxa and Spaced Linux,
built on **Qwen3.5-0.8B** (on this machine in Ollama as `qwen3.5-0.8b-q4km:latest`; the plan was
written for a 0.5B base and `qwen2.5:0.5b` is still the model shipping in Voxa today).
See [plan.md](plan.md). Nothing is trained or released yet.


Definitely going to use this:  https://github.com/jcpsimmons/abliteration-walkthrough

Then we will do some training based on qwen flash next, claude, and chatgpt.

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
