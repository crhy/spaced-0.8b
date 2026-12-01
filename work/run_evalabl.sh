#!/bin/bash
work/venv/bin/python eval/run.py --model spaced:0.8b-abl --convo-system modelfile > work/eval_abl.log 2>&1
echo DONE_EVALABL >> work/eval_abl.log
