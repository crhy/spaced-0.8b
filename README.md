# spaced-0.8b

Planning and tooling for **Spaced:0.8b**, the small language model for Voxa and Spaced Linux.
See [plan.md](plan.md). Nothing is trained or released yet.


Definitely going to use this:  https://github.com/jcpsimmons/abliteration-walkthrough

Then we will do some training based on qwen flash next, claude, and chatgpt.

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

