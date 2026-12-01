#!/bin/bash
# wait for sweep, then edit weights, then run the full convert+quant+ollama+eval
# pipeline. Only proceeds to eval if the edit saved a checkpoint.
cd /home/rhy/strata-fleet/repos/spaced-0.8b
while ! grep -q DONE_SWEEP work/sweep.log 2>/dev/null; do sleep 15; done
work/venv/bin/python scripts/abliterate.py edit > work/edit.log 2>&1
echo "EDIT_RC=$?" >> work/edit.log
if ls work/abliterated/*.safetensors >/dev/null 2>&1; then
  bash scripts/ablate_eval.sh > work/eval.log 2>&1
  echo "EVAL_RC=$?" >> work/eval.log
  echo DONE_CHAIN >> work/eval.log
else
  echo "ABLITERATED_CHECKPOINT_MISSING -> not running eval" >> work/eval.log
  echo DONE_CHAIN >> work/eval.log
fi
