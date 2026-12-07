"""Voxa brain-path adapter: inject stored facts before the model answers.

Mirrors LMLM's generate_with_lookup: the model never answers a stored fact
from its weights; the DB value is put in front of it as context.
See docs/factbase-voxa.md for where this plugs into the Voxa repo.
"""
from __future__ import annotations

from pathlib import Path

from .db import FactDB
from .generate import UNKNOWN_REPLY, generate
from .ingest import default_dirs
from .query import ask
from .schema import Schema


def fact_context(question: str, db_path: Path | str | None = None) -> str:
    """Facts matching `question` as a context string ('' when nothing fits)."""
    db_file = db_path or default_dirs()["db"]
    if not Path(db_file).exists():
        return ""
    db = FactDB(db_file)
    try:
        ans = ask(db, Schema(), question)
        if not ans or not ans.rows:
            return ""
        lines = [f"- {r['entity']} {r['relation']} = {r['value']} "
                 f"(from {r['source']}:{r['line']})" for r in ans.rows]
        return ("Known facts from the user's factbase (use these, quote the "
                "source):\n" + "\n".join(lines))
    finally:
        db.close()


def db_answer(question: str, db_path: Path | str | None = None,
              model: str = "spaced:0.8b-db", base_url: str = "http://127.0.0.1:11434",
              system: str | None = None, **kw):
    """The LMLM db-query answer for the Voxa brain path (task s03 step 3).

    Same contract as factbase.generate.generate: the model emits the query span
    `<|db_retrieve|>entity|relation<|/db|>`, the runtime fills the value from
    facts.db (fuzzy entity lookup) and lets the model continue; an unknown key
    yields "I don't have that stored.". Returns (spoken_text, meta).
    """
    return generate(question, db_path or default_dirs()["db"], model,
                    base_url, system=system, **kw)
