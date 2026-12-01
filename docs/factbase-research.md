# factbase research: the LMLM idea, and what is realistic on this PC

## The paper rhY asked for

rhY's source ("LMLM", said to be ICLR 2026) is real and found:

- **Paper**: *Pre-training Limited Memory Language Models with Internal and
  External Knowledge* — Linxi Zhao, Sofian Zalouk, Christian K. Belardi,
  Justin Lovelace, Jin Peng Zhou, Ryan Thomas Noonan, Dongyoung Go,
  Kilian Q. Weinberger, Yoav Artzi, Jennifer J. Sun.
  arXiv:2505.15962 (v1 2025-05-21, v3 2025-10-02), **ICLR 2026 Poster**
  (verified on OpenReview, forum cvztBvlglK).
- **Code/data**: https://github.com/kilian-group/LMLM (MIT license), models
  and a 54.6M-triplet database on Hugging Face (`kilian-group/LMLM*`).
- Related follow-up: *Co-LMLM: Continuous-Query Limited Memory Language
  Models*, arXiv:2607.07707 (July 2026), and *Auditing Forgetting in Limited
  Memory Language Models*, arXiv:2607.00605 — both from the same group's
  line of work.

## What LMLM actually does

1. An **annotator model** (LLaMA-3.1-8B, LoRA-tuned on GPT-4-labelled data)
   reads the pre-training corpus and inserts query tokens inline:
   `[dblookup('Entity', 'Relation') -> Value]`.
2. The retrieved **value is masked from the training loss** — the model sees
   the query token and the DB value but is never supervised to predict the
   value, so it learns to *copy from the lookup* instead of memorising the
   fact in its weights.
3. At inference, generation interleaves DB lookups
   (`generate_with_lookup`); retrieval is cosine similarity over
   sentence-transformer embeddings (all-MiniLM-L6-v2), threshold 0.6.
4. **Unlearning = deleting the row from the database.** The audit paper
   (2607.00605) measures this: parametric leakage after deletion is near
   zero; what survives is near-neighbour retrieval, i.e. the DB admin
   controls forgetting.

## What is and is not realistic here

Not realistic on this PC: the pre-training itself. The paper's smallest
model (LLaMA2-176M) was pre-trained for ~105k steps on 8×H100 for a
382M model; the annotator corpus labelling took 64 GPUs ~2 days. We have a
CPU + Ollama box with 0.5–0.8B models.

What is realistic, and is what factbase implements — the *architecture* of
LMLM without the GPU pre-training:

- **Facts live in a database, not in the weights.** Our DB is SQLite
  (`~/factbase/facts.db`) with rows `(entity, relation, value, source, line,
  date, confidence)`.
- **Update = row replace, unlearning = row delete.** Same contract as the
  paper: deleting the row removes the fact from the model's reachable world,
  and the audit paper shows parametric leakage is ~0 for this class of model.
- **The model never answers stored facts from memory**; a lookup step puts
  the DB value in front of it as context (the Voxa adapter, step 4, mirrors
  `generate_with_lookup`).
- **Annotator substitution**: LMLM's annotator is an 8B fine-tune; we use
  Ollama small models with JSON-schema-constrained decoding (the `format`
  parameter) for extraction. Extraction quality (not fluency) is the limit
  of a 0.8B model, so we measure precision/recall on a gold set and keep a
  rule extractor for the cheap, exact part.
- **Single/multi-valued relations** formalise what the DB enforces:
  single-valued relations (born_in, capital_of, …) replace on conflict —
  the paper's "editable knowledge base" — while negations delete rows.

## Where the DB fits for spaced-0.8b

plan.md §3 already says "knowledge is retrieved, not in the weights"; factbase
is that idea applied to *rhY's own facts* (a personal fact memory rhY can
feed by hand with text files while both models are offline), with the
contradiction and history handling the paper gets from its 54.6M-triplet DB.
Nothing here touches ~/Strata-HotRod or needs the GPU.
