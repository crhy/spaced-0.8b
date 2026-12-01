# factbase x Voxa: where the lookup step plugs in (no Voxa edits yet)

This task does NOT touch the Voxa repo. It provides `factbase/voxa_adapter.py`
(`fact_context(question) -> str`) and this note says where it belongs.

## What to add in Voxa

Voxa answers conversational questions through `Conversation`
(`voxa/window.py`, `CONVERSATION_SYSTEM_PROMPT` at line ~167, messages built
with `system_prompt` + turns at line ~3796 `messages(...)`). Before the model
call, Voxa should:

1. `from factbase.voxa_adapter import fact_context` (factbase is pure stdlib,
   importable as a vendored package or via PYTHONPATH).
2. `ctx = fact_context(user_text)` — fuzzy-matches the entity + relation of
   the user's question against `~/factbase/facts.db`.
3. If `ctx` is non-empty, append it to the system message (or a fresh
   `role:"system"` message right before the user turn), so the model words
   the answer FROM the DB value and quotes the source file.

That is the whole "lookup before generation" step; it mirrors LMLM's
`generate_with_lookup` (arXiv:2505.15962) at zero training cost. Deletion:
`factbase forget` (or a negation in an ingested doc) removes the row, so the
fact disappears from Voxa's answer path the same way LMLM's unlearning does.

## Why not edit voxa now

- The task scope says no voxa edits; and Voxa's tests (GTK + flatpak) are
  already a separate gate.
- The adapter keeps its own test (`tests/factbase/test_voxa_adapter.py`) so a
  later voxa-side task can wire one call plus one test without touching
  factbase.

## Interface

```python
fact_context(question, db_path=None) -> str
# ''  -> no stored fact, answer as usual
# non-empty -> prepend to system prompt verbatim
```

`db_path` defaults to `~/factbase/facts.db` (overridable with `FACTBASE_DIR`).
SQLite is opened read-mostly per call; if it ever gets hot, Voxa can keep one
`FactDB` handle open (`factbase.db.FactDB`) and call `query.ask` directly.
