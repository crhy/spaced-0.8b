#!/bin/sh
# task s01c gate: `sh scripts/s01_gate.sh spaced:0.8b-lora3`
# exits 1 unless overall >= 89.1, unknown >= 68.2, live-2026-11-30 >= 80,
# canned phrase family <= 2%, refusals 0, made-up <= 1 (prints every number).
model=${1:?usage: s01_gate.sh <ollama-model-tag>}
cd "$(dirname "$0")/.." || exit 1
python3 scripts/s01_gate.py --model "$model" || exit 1
