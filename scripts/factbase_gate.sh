#!/bin/sh
# Gate for task s02 (factbase). Run from the repo root.
set -e
cd "$(dirname "$0")/.."

echo "== pytest =="
python3 -m pytest tests/factbase -q

echo "== gold metrics (rules mode, the default extractor) =="
python3 scripts/factbase_eval.py rules > /tmp/factbase-gate-gold.txt
grep -E "mode=rules precision=1|precision=[01]\.[9]" /tmp/factbase-gate-gold.txt >/dev/null
grep -E "contradictions=10/10" /tmp/factbase-gate-gold.txt >/dev/null
grep -E "missing: -$" /tmp/factbase-gate-gold.txt >/dev/null
grep -E "extra: -$" /tmp/factbase-gate-gold.txt >/dev/null
sed -n 's/^mode=/mode=/p' /tmp/factbase-gate-gold.txt

echo "== 2-doc contradiction demo (CLI) =="
DEMO=$(mktemp -d)
mkdir -p "$DEMO/inbox"
printf 'Marie Curie was born in Warsaw.\n' > "$DEMO/inbox/01_a.txt"
printf 'Marie Curie was born in Paris.\n' > "$DEMO/inbox/02_b.txt"
FACTBASE_DIR="$DEMO" factbase ingest | tee /tmp/factbase-gate-demo.txt
grep "replaced" /tmp/factbase-gate-demo.txt >/dev/null
FACTBASE_DIR="$DEMO" factbase list | tee /tmp/factbase-gate-list.txt
grep "Paris" /tmp/factbase-gate-list.txt >/dev/null
grep "Warsaw" /tmp/factbase-gate-list.txt && exit 1
rm -rf "$DEMO" /tmp/factbase-gate-*.txt
echo "GATE OK"
