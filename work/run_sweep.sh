#!/bin/bash
work/venv/bin/python scripts/abliterate.py sweep > work/sweep.log 2>&1
echo DONE_SWEEP >> work/sweep.log
