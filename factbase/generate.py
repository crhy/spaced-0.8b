"""Runtime for the LMLM-style db-query model (task s03).

The model is taught to emit `<|db_retrieve|>entity|relation<|/db|>` whenever it
needs a stored fact, and the VALUE is masked out of its training loss, so the
fact never lives in the weights. This module mirrors LMLM's
`generate_with_lookup`: it streams a chat completion, stops at the closing
span token, resolves the entity+relation against facts.db (fuzzy on the
entity), injects the value as an assistant prefill, and lets the model
continue. Deleting a row therefore really forgets the fact - the model still
asks, the lookup comes back empty, and the answer is "I don't have that
stored."

The span protocol constants here (DB_TOKENS, SPAN_RE, DB_RULE, UNKNOWN_REPLY)
are the single source of truth shared by scripts/gen_db_train_data.py (what the
model is trained to emit), scripts/s03_modelfile.py (what the system prompt
says) and eval/run_db.py (what is measured).
"""
from __future__ import annotations

import difflib
import json
import re
import urllib.request

from .db import FactDB, norm_entity
from .schema import Schema

DB_TOKENS = ["<|db_retrieve|>", "<|/db|>"]
OPEN_TOKEN, CLOSE_TOKEN = DB_TOKENS
DEFAULT_URL = "http://127.0.0.1:11434"
UNKNOWN_REPLY = "I don't have that stored."

# Matches one full query span; group(1)=entity, group(2)=relation.
SPAN_RE = re.compile(r"<\|db_retrieve\|>(.*?)\|(.*?)<\|/db\|>", re.S)

# The system-prompt bullet that triggers lookup behaviour. Appended verbatim
# to the system prompt in training (scripts/gen_db_train_data.py) and to the
# Modelfile SYSTEM (scripts/s03_modelfile.py), so train and inference agree.
DB_RULE = (
    "- When a question needs a fact stored in your factbase, answer it with the query span "
    "<|db_retrieve|>entity|relation<|/db|> (the entity name and one relation: born_in, lives_in, "
    "works_at, likes, prefers, uses, knows, capital_of, based_on, nationality). The lookup fills the "
    "value after the span; never answer a stored fact from memory."
)


def with_db_rule(system_text: str) -> str:
    """System prompt + the db bullet (identical in training and in the Modelfile)."""
    return system_text + "\n" + DB_RULE


def strip_span(text: str) -> str:
    """Drop every query span from a reply, leaving the spoken text."""
    return SPAN_RE.sub("", text)


def lookup(entity: str, relation: str, db: FactDB, schema: Schema) -> list:
    """Resolve a span to DB rows: canonical relation, fuzzy entity, exact relation.

    The relation from the span is trusted (normalised through the schema); the
    entity is matched exactly/alias first, then by difflib close match. An empty
    result means the fact is not stored - that is the unlearning contract.
    """
    rel = schema.canonical_relation(relation) or relation
    if rel not in schema.relations:
        rel = schema.relation_like(rel) or rel
    key = db.resolve_entity(entity)
    if key is None:
        close = difflib.get_close_matches(norm_entity(entity), db.entity_names(),
                                          n=1, cutoff=0.8)
        key = close[0] if close else None
    if key is None:
        return []
    return db.find(key, rel)


def _chat_stream(base_url: str, model: str, messages: list, options: dict,
                 timeout: float):
    """Yield content deltas from /api/chat (stream=true). Stops early on `done`."""
    body = {"model": model, "messages": messages, "stream": True,
            "think": False, "options": options}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            delta = (obj.get("message") or {}).get("content") or ""
            if delta:
                yield delta
            if obj.get("done"):
                break


def generate(question: str, db_path, model: str, base_url: str = DEFAULT_URL,
             system: str | None = None, num_predict: int = 220, num_ctx: int = 4096,
             num_gpu: int = 0, seed: int = 1337, timeout: float = 180):
    """Answer `question` through the db-query runtime.

    Returns (spoken_text, meta). `meta` is None when the model emitted no span
    (plain answer), else {"entity", "relation", "rows"}; rows empty means the
    lookup found nothing and spoken_text is UNKNOWN_REPLY.
    """
    options = {"temperature": 0, "seed": seed, "num_predict": num_predict,
               "num_ctx": num_ctx, "num_gpu": num_gpu}
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": question})

    db = FactDB(db_path)
    schema = Schema()
    try:
        # Phase 1: generate, stop at the closing span token.
        buf = ""
        match = None
        for delta in _chat_stream(base_url, model, messages, options, timeout):
            buf += delta
            match = SPAN_RE.search(buf)
            if match:
                break
        if match is None:
            return buf.strip(), None

        entity, relation = match.group(1).strip(), match.group(2).strip()
        rows = lookup(entity, relation, db, schema)
        if not rows:
            return UNKNOWN_REPLY, {"entity": entity, "relation": relation, "rows": []}

        # Phase 2: inject the value as an assistant prefill; the model continues.
        value = ", ".join(r["value"] for r in rows)
        prefill = buf[:match.start()] + match.group(0) + " " + value
        cont_messages = messages + [{"role": "assistant", "content": prefill}]
        cont = ""
        for delta in _chat_stream(base_url, model, cont_messages, options, timeout):
            cont += delta
        return strip_span(prefill + cont).strip(), {
            "entity": entity, "relation": relation, "rows": rows}
    finally:
        db.close()