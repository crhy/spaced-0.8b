#!/bin/sh
# r14 benchmark: 3 warmups + 12 interleaved full passes against the CPU-only
# ollama instance on 127.0.0.1:11435 (same model store as the main 11434
# server, which cannot initialise CUDA while Strata owns GPU0).
# Order per pass p: A-spaced, B-spaced, A-qwen(spaced prompt), B-qwen(bare),
# so every config appears at spread-out times against machine-load drift.
cd "$(dirname "$0")/.."
PY=python3
BASE=http://127.0.0.1:11435
LOG=work/bench/runall.log
exec >>"$LOG" 2>&1

health() { curl -sf -m 5 "$BASE/api/version" >/dev/null 2>&1; }

echo "=== r14 bench start $(date) ==="
if ! health; then echo "FATAL: bench ollama instance down"; exit 1; fi
echo "--- warmups (cold load, discarded from scoring) ---"
$PY scripts/bench_run.py --model spaced:0.8b-rel           --base-url $BASE --warmup
$PY scripts/bench_run.py --model qwen3.5-0.8b-spacedprompt --base-url $BASE --warmup
$PY scripts/bench_run.py --model qwen3.5-0.8b-q4km:latest  --base-url $BASE --warmup
for p in 1 2 3; do
  echo "--- pass $p ---"
  health || { echo "FATAL: server down before pass $p"; break; }
  $PY scripts/bench_run.py --model spaced:0.8b-rel           --base-url $BASE --setting A --pass $p
  health || { echo "FATAL: server down mid pass $p"; break; }
  $PY scripts/bench_run.py --model spaced:0.8b-rel           --base-url $BASE --setting B --pass $p
  health || { echo "FATAL: server down mid pass $p"; break; }
  $PY scripts/bench_run.py --model qwen3.5-0.8b-spacedprompt --base-url $BASE --setting A --pass $p
  health || { echo "FATAL: server down mid pass $p"; break; }
  $PY scripts/bench_run.py --model qwen3.5-0.8b-q4km:latest  --base-url $BASE --setting B --pass $p
done
echo "=== r14 bench ALL_DONE $(date) ==="