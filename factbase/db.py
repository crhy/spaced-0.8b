"""SQLite storage for factbase: facts, history, entity aliases."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS facts(
  id INTEGER PRIMARY KEY,
  entity TEXT NOT NULL,
  entity_key TEXT NOT NULL,
  relation TEXT NOT NULL,
  value TEXT NOT NULL,
  source TEXT,
  line INTEGER,
  date TEXT,
  confidence REAL DEFAULT 0.8
);
CREATE UNIQUE INDEX IF NOT EXISTS facts_uq ON facts(entity_key, relation, value);
CREATE INDEX IF NOT EXISTS facts_er ON facts(entity_key, relation);

CREATE TABLE IF NOT EXISTS history(
  id INTEGER PRIMARY KEY,
  fact_id INTEGER,
  entity TEXT,
  entity_key TEXT,
  relation TEXT,
  value TEXT,
  source TEXT,
  line INTEGER,
  date TEXT,
  confidence REAL,
  removed_at TEXT,
  reason TEXT
);

CREATE TABLE IF NOT EXISTS aliases(
  alias TEXT PRIMARY KEY,
  entity_key TEXT NOT NULL
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def norm_entity(name: str) -> str:
    e = name.strip().lower()
    e = e.rstrip(".")
    if e.endswith("'s"):
        e = e[:-2]
    elif e.endswith("s'"):
        e = e[:-2]
    return " ".join(e.split())


def norm_value(name: str) -> str:
    v = name.strip().strip(".,;:!?").strip()
    for art in ("the ", "a ", "an "):
        if v.lower().startswith(art):
            v = v[len(art):]
    return " ".join(v.split())


class FactDB:
    def __init__(self, path: Path | str):
        self.path = str(path)
        self.con = sqlite3.connect(self.path)
        self.con.row_factory = sqlite3.Row
        self.con.executescript(SCHEMA_SQL)

    def close(self) -> None:
        self.con.close()

    # -- facts ---------------------------------------------------------------
    def get(self, fact_id: int) -> sqlite3.Row | None:
        return self.con.execute(
            "SELECT * FROM facts WHERE id=?", (fact_id,)).fetchone()

    def find(self, entity_key: str, relation: str | None = None,
             value: str | None = None) -> list[sqlite3.Row]:
        q = "SELECT * FROM facts WHERE entity_key=?"
        p: list = [entity_key]
        if relation is not None:
            q += " AND relation=?"
            p.append(relation)
        if value is not None:
            q += " AND value=?"
            p.append(value)
        return self.con.execute(q, p).fetchall()

    def insert(self, entity: str, relation: str, value: str,
               source: str = "", line: int = 0, confidence: float = 0.8) -> sqlite3.Row:
        key = norm_entity(entity)
        value = norm_value(value)
        row = self.con.execute(
            "INSERT INTO facts(entity, entity_key, relation, value, source, line,"
            " date, confidence) VALUES(?,?,?,?,?,?,?,?)",
            (entity.strip(), key, relation, value, source, line,
             datetime.now().date().isoformat(), confidence),
        )
        self.con.commit()
        return self.con.execute("SELECT * FROM facts WHERE id=?",
                                (row.lastrowid,)).fetchone()

    def delete(self, fact_id: int, reason: str) -> sqlite3.Row | None:
        row = self.get(fact_id)
        if row is None:
            return None
        self._to_history(row, reason)
        self.con.execute("DELETE FROM facts WHERE id=?", (fact_id,))
        self.con.commit()
        return row

    def retire(self, fact_id: int, reason: str) -> sqlite3.Row | None:
        """Move a row to history and delete it from facts."""
        row = self.get(fact_id)
        if row is None:
            return None
        self._to_history(row, reason)
        self.con.execute("DELETE FROM facts WHERE id=?", (fact_id,))
        self.con.commit()
        return row

    def update_confidence(self, fact_id: int, confidence: float) -> None:
        self.con.execute(
            "UPDATE facts SET confidence=MAX(confidence, ?) WHERE id=?",
            (confidence, fact_id))
        self.con.commit()

    def _to_history(self, row: sqlite3.Row, reason: str) -> None:
        self.con.execute(
            "INSERT INTO history(fact_id, entity, entity_key, relation, value,"
            " source, line, date, confidence, removed_at, reason)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (row["id"], row["entity"], row["entity_key"], row["relation"],
             row["value"], row["source"], row["line"], row["date"],
             row["confidence"], now_iso(), reason))

    def all_facts(self) -> list[sqlite3.Row]:
        return self.con.execute(
            "SELECT * FROM facts ORDER BY entity_key, relation, value").fetchall()

    def history_for(self, entity_key: str, relation: str) -> list[sqlite3.Row]:
        return self.con.execute(
            "SELECT * FROM history WHERE entity_key=? AND relation=?"
            " ORDER BY id", (entity_key, relation)).fetchall()

    # -- aliases -------------------------------------------------------------
    def add_alias(self, alias: str, entity_key: str) -> None:
        self.con.execute(
            "INSERT OR IGNORE INTO aliases(alias, entity_key) VALUES(?,?)",
            (norm_entity(alias), entity_key))
        self.con.commit()

    def entity_names(self) -> list[str]:
        return [r["entity_key"] for r in self.con.execute(
            "SELECT DISTINCT entity_key FROM facts")]

    def resolve_entity(self, phrase: str) -> str | None:
        """Exact or alias match only (ingest must never fuzzy-merge names)."""
        key = norm_entity(phrase)
        if not key:
            return None
        row = self.con.execute(
            "SELECT entity_key FROM facts WHERE entity_key=? LIMIT 1",
            (key,)).fetchone()
        if row:
            return row["entity_key"]
        row = self.con.execute(
            "SELECT entity_key FROM aliases WHERE alias=?", (key,)).fetchone()
        if row:
            return row["entity_key"]
        return None
