#!/bin/bash
# s01b probe: does the lora2 weights' unknown-group behaviour respond to the
# served prompt at all? Creates spaced:0.8b-probe (same lora2 GGUF, one extra
# Modelfile rule about questions that have no answer) and runs the full eval.
cd /home/rhy/strata-fleet/repos/spaced-0.8b || exit 1
ollama create spaced:0.8b-probe -f work/Modelfile.probe > work/probe-create.log 2>&1 || {
  echo create_failed > work/PROBE_FAILED; exit 1; }
python3 eval/run.py --model spaced:0.8b-probe --convo-system modelfile > work/probe-eval.log 2>&1 || {
  echo eval_failed > work/PROBE_FAILED; exit 1; }
echo DONE > work/DONE_PROBE
