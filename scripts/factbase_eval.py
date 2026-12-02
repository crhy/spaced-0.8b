#!/usr/bin/env python3
"""Gold-set measurement for factbase extractors.

Usage: scripts/factbase_eval.py [rules|llm|hybrid]
Prints precision/recall/contradictions for that mode. LLM modes talk to
Ollama once per gold doc; keep the terminal in view (stdout flushes).
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factbase.db import FactDB                      # noqa: E402
from factbase.ingest import Ingester                # noqa: E402
from factbase.schema import Schema                  # noqa: E402

GOLD = Path(__file__).resolve().parent.parent / "tests" / "factbase" / "gold"
MANIFEST = json.loads((GOLD / "manifest.json").read_text(encoding="utf-8"))


def main(mode: str) -> int:
    schema = Schema()
    tmp = Path(tempfile.mkdtemp(prefix="factbase-eval."))
    db = FactDB(tmp / "facts.db")
    use_rules = mode in ("rules", "hybrid")
    use_llm = mode in ("llm", "hybrid")

    class EvalIngester(Ingester):
        """rules optional; LLM alone when rules are off."""

        def apply_text(self, text, source):
            from factbase.extract import extract_rules, llm_extract, merge_extractions
            log = []
            rules = extract_rules(text, schema) if use_rules else []
            llm = llm_extract(text, schema) if use_llm else None
            if not use_rules:
                extractions = llm or []
            else:
                extractions = merge_extractions(rules, llm)
            for x in extractions:
                if x["kind"] == "negate":
                    log.extend(self._negate(x, source))
                else:
                    log.extend(self._add(x, source))
            return log

    ing = EvalIngester(db, schema, use_llm=False)
    docs = sorted(MANIFEST["docs"])
    for i, name in enumerate(docs, 1):
        print(f"[{i}/{len(docs)}] {name}", flush=True) if use_llm else None
        ing.apply_text((GOLD / name).read_text(encoding="utf-8"), name)

    extracted = {(r["entity_key"], r["relation"], r["value"].lower())
                 for r in db.all_facts()}
    firsts = {c["first"] for c in MANIFEST["contradictions"]}
    expected = set()
    for name, triples in MANIFEST["docs"].items():
        if name not in firsts:
            expected.update(tuple(t) for t in triples)
    tp = len(extracted & expected)
    p = tp / len(extracted) if extracted else 0.0
    r = tp / len(expected) if expected else 0.0
    resolved = 0
    for c in MANIFEST["contradictions"]:
        rows = db.find(c["entity"], c["relation"])
        vals = {x["value"].lower() for x in rows}
        hist = {h["value"].lower() for h in db.history_for(c["entity"],
                                                          c["relation"])}
        resolved += ((c["old"] not in vals and c["old"] in hist)
                     if c["final"] is None
                     else vals == {c["final"]} and c["old"] in hist)
    print(f"mode={mode} precision={p:.3f} recall={r:.3f} "
          f"contradictions={resolved}/{len(MANIFEST['contradictions'])}")
    print("missing:", sorted(expected - extracted) or "-")
    print("extra:", sorted(extracted - expected) or "-")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "rules"))
