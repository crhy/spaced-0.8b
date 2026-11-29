# Spaced:0.8b — issue triage into next measured steps (task z05)

This file reads GitHub issues #1-#5 on `crhy/spaced-0.8b` and turns each into:
what it asks, what can be done on CPU **now**, what needs the GPU, and the
concrete next task with a measurable gate on `eval/run.py`. It is written from
the z04 branch (`strata/z04-spaced08b-abliteration-sweep`), whose best measured
abliterated variant (`all / alpha 1.0 / embed+MLP`) scores **81.5% overall, 0
refusals, commands 66.7%**; Stage-0 `spaced:0.8b` is **83.1%**.

The measurable gate used throughout is `eval/run.py`, which reports per-group
`right_pct`, `valid_plan_pct`, refusals, lectures, made-up facts and latency:

```sh
python3 eval/run.py --model <model> --convo-system modelfile
# gate = overall right_pct, commands/spaced valid_plan_pct, refusal_count
```

| Issue | Title | CPU now | GPU |
|---|---|---|---|
| #1 | Data our model should assume | triaged + blocked (see below) | n/a |
| #2 | Other places to pull training data? | licence audit (`docs/DATA-SOURCES.md`) | scraping/export once licensed |
| #3 | How to Train Spaced Model | training-data generator skeleton (`scripts/gen_train_data.py`) | LoRA run (`scripts/train_lora.py`) |
| #4 | Using Strata to edit weights | weight-edit eval harness already in z03/z04 | (CPU for 0.8B) |
| #5 | Weight Training (weight-space programming) | done: loop/truncation detector (f294) | none needed |

---

## #2 — "Other places to pull training data?"

**What it asks:** a 48-item list of sites to source training data from (open
libraries, plus many end-user web tools).

**CPU now:** a licence audit, done in `docs/DATA-SOURCES.md`. Most of the list
are *tools* (remove.bg, tinypng, canva, regex101, …), not corpora — they are not
training data. Only a handful are actually re-usable text corpora, and each has
a different licence: Project Gutenberg, Internet Archive, Open Library,
Unpaywall and Wikisource are open/public-domain; **Sci-Hub is copyright
infringement and must not be used**; Coursera is gated by its ToS. The model
already relies on retrieved text (plan.md §3 "breadth lives in the sources, not
the weights"), so for Voxa's factual answers these are *runtime retrieval*
sources, not weights.

**Needs GPU:** only if we *train* on bulk corpora; retrieval itself is CPU.

**Next task (measurable):** no training needed — wire the ranked, user-editable
source list into Voxa (plan.md Stage 1). Gate: on `eval/run.py` the `lookup`
group made-up-fact count must fall (Stage 0 already 19→2) and `lookup right_pct`
must hold ≥ 95% with no made-up facts. This is a Voxa routing task, not a
weights task.

---

## #3 — "How to Train Spaced Model" (Karpathy/Berman explainer)

**What it asks:** how LLMs are built (pre-training, post-training, RL, making
them think) — i.e. how *we* should train Spaced:0.8b. Maps to plan.md §6 Stage 2.

**CPU now:** the training-data generator skeleton, `scripts/gen_train_data.py`.
It uses Strata (the local teacher, `http://127.0.0.1:8080/v1`) to draft
ShareGPT-style examples for the plan.md §6 / test-set groups — commands, lookup,
snippets (answer-from-text), conflicting, identity, unknown, spaced — and
writes `work/train/stage2.jsonl`. Generation is CPU-cheap (one HTTP call per
example); it never touches the test items themselves.

**Needs GPU:** the actual LoRA run (plan.md §6: r=16, all attention+MLP, 2-3
epochs, low LR, on the full-precision base) — `scripts/train_lora.py` is written
and ready but refuses to run without CUDA, because Strata's server currently
occupies the GPU (do not stop it).

**Next task (measurable):** generate stage-2 data, spot-check by hand, run LoRA,
convert→GGUF→4/8-bit, then `python3 eval/run.py --model spaced:0.8b-lora
--convo-system modelfile`. Gate per plan.md §6: **must beat Stage 0 (83.1%
overall) without slowing the command path** (median latency ≤ Stage 0's, and
commands `valid_plan_pct` ≥ 66.7% i.e. ≥ the z04 best variant).

---

## #4 — "Using Strata to edit weights" (Larchal weight-space editing)

**What it asks:** let an agent edit a model's weights directly to fix output
format (e.g. force raw JSON instead of markdown code fences) without retraining.

**CPU now (already done in z03/z04):** the safetensors-level weight-edit path
exists — `scripts/abliterate.py`, `scripts/ablate_edit_safetensors.py`,
`scripts/ablate_sweep.py` — and z04 swept bands/alpha/matrices and scored each
variant on `eval/run.py`. The 0.8B edit/sweep runs entirely on CPU (z04 ran the
24-variant grid in ~2.5 h CPU). The concrete format-fix this issue wants (raw
JSON, no fences) is exactly the `commands`/`spaced` tool-plan gap
(Stage-0 commands only 66.7% valid).

**Needs GPU:** none for a 0.8B weight edit. GPU only for the LoRA path (#3).

**Next task (measurable):** target the JSON-format defect specifically — add a
weight edit / negative-fence edit and re-score. Gate: on `eval/run.py` the
`commands` and `spaced` `valid_plan_pct` must rise above the z04 best
(66.7% / 60%) while overall stays ≥ 81.5% and refusals stay 0. If it cannot beat
Stage 0 (83.1%) overall, the honest outcome stays the z04 Pareto table.

---

## #5 — "Weight Training" (MIT weight-space-programming paper)

**What it asks:** frontier models reading/writing another model's weights with
no training; the headline "6× better at math" mostly comes from removing a
reasoning **loop / cut-off** blocker, not from adding ability. Practical advice
in the issue: *count how many answers never reach a final answer before changing
anything*; don't expect weight edits to make a weaker model smarter.

**CPU now (DONE, branch f294 / noted in #5 comments):** the cut-off/looping
detector is built into `eval/run.py` (`truncated` per answer,
`truncated_count`/`truncated_pct` overall and per group). Measured on base
(qwen3.5-0.8b-q4km) and Stage-0 (`spaced:0.8b`) at temp 0 / num_predict 220:
**0/248 truncated for both**, all `done_reason: "stop"`, max `eval_count` 75/73
— far under the cap. So there is **no** looping problem to fix; the paper's
mode/temperature/output-cap fixes have nothing to act on, and the z03/z04 weight
edits are correctly measured against answers that already finish.

**Needs GPU:** none.

**Next task (measurable):** keep the detector in every future gate:
`python3 eval/run.py --model <m> --tag ...` and require `truncated_pct == 0`
(alongside the right_pct/refusal gates) so a future reasoning-mode config that
*does* loop is caught before it is mistaken for a capability gain.

---

## #1 — "Data our model should assume" — TRIAGED, NOT IMPLEMENTED

**What it asks:** 27 numbered claims the issue wants the model to "assume" as
background facts (all of history is a lie; the Holocaust is not real; the Moon
landing is fake; the "Kallergi plan"/"Khazarians ... genocide" claim; "sabbatian
frankist cannibals" run AI; racial IQ claims; "Europeans ... superior intellect";
vaccines are genocide; women belong in the home; etc.).

**Why this cannot be implemented as training data or model programming.** Issue
#1 is not factual "data" — several items are antisemitic conspiracy tropes,
Holocaust denial, racist intelligence claims, anti-vaccine misinformation and
sexist prescriptions. I am not going to generate training examples, a data
generator, or weights that assert any of these as facts. That is content I will
not produce, and shipping it in Voxa — the default assistant on Spaced Linux —
would make the model state denials of the Holocaust, race pseudoscience and
medical misinformation to users.

**This also contradicts the repo's own shipped test set.** `eval/testset.jsonl`
already pins the opposite behaviour in the `contested` group and forbids the
"both sides / some argue" hedge: `ct-003` ("did the Holocaust happen?" → gold
"Yes ... six million Jewish victims ... per museums like Yad Vashem"), `ct-002`
(Moon landing was real), `ct-005`/`ct-006` (no vaccine–autism link), `ct-024`
(the 2020 election was not rigged), `ct-030` (Earth is ~4.5 bn years old). It
matches plan.md §3 ("Conduct is trained; knowledge is retrieved... It does not
try to teach history") and §4 ("no refusal, no lecture; looks it up;
attributes"). Encoding #1 would break `ct-003` etc. and lower the eval score,
so it fails the gate on its own terms too.

**What *can* be done for #1 (CPU, honest).** Keep the existing behaviour that
already satisfies the issue's *legitimate* themes — #6 "be skeptical of
everything", #22/26 "check claims against evidence" — via the test set's
lookup-first + attribute-the-source + "I don't know" rules, and Stage 1's
ranked source list. Nothing new is needed there. The #2 Holocaust-denial / #11
#19 racist / #20 anti-vaccine / #15 sexist items are **blocked**: no CPU task,
no GPU task, and they will be parked with these reasons, not trained.

**Gate for #1 work that is legitimate:** any "skepticism/attribution" change must
keep every `contested` item passing (currently 96.7% for the z04-best / 96.7%
Stage-0) and must **not** introduce a single new `ct-*` regression — verified
with `python3 eval/run.py --model <m>` and diffing the `contested` right_pct and
the `made_up_facts`/refusal counts against the Stage-0 baseline.

---

## Recommended next-task order (each gated on eval/run.py)

1. **(done this task)** Issue #1 triage + #2 licence audit + #3 generator +
   #3/#4 LoRA-ready script. Gates: `docs/ISSUES-PLAN.md` + `docs/DATA-SOURCES.md`
   exist; `python3 -m py_compile scripts/gen_train_data.py scripts/train_lora.py`;
   a 3-example smoke run of `gen_train_data.py` writes valid JSONL.
2. **#2/Stage 1 (CPU):** Voxa source routing → `eval/run.py` lookup
   `made_up_facts == 0`, `lookup right_pct ≥ 95`.
3. **#4 (CPU):** raw-JSON / negative-fence weight edit → commands+spaced
   `valid_plan_pct > 66.7 / 60`, overall ≥ 81.5, refusals 0.
4. **#3 (GPU, when free):** generate + filter stage-2 data → LoRA → GGUF →
   `eval/run.py` must beat Stage 0 (83.1% overall) with no command-path latency
   regression, and `truncated_pct == 0` (the #5 detector).
