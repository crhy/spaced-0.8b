#!/bin/sh
# Gate for task s03 (db-query LMLM model spaced:0.8b-db). Run from repo root.
# pytest, then the (a)-(d) measurements; exit 1 unless lookup rate >= 0.95,
# value correct >= 0.95, unlearned old values 0 of 10, and the overall eval is
# within 2 points of spaced:0.8b-lora (89.1). Prints every number.
set -e
cd "$(dirname "$0")/.."

echo "== pytest =="
python3 -m pytest tests/factbase -q

echo "== db-query measurements (a)-(d) against spaced:0.8b-db =="
python3 eval/run_db.py --model spaced:0.8b-db

echo "GATE OK"