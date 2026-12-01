#!/bin/bash
work/venv/bin/python scripts/abliterate.py directions > work/directions.log 2>&1
echo DONE_DIR >> work/directions.log
