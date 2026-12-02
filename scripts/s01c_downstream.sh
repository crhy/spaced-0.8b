#!/bin/bash
# task s01c downstream: after train3's LoRA merge finishes, convert + quantise
# Q4_K_M, create spaced:0.8b-lora3 with work/Modelfile.lora (the stage-0 prompt,
# new GGUF) and run the 260-item eval. Mirrors scripts/s01_downstream.sh and
# z06's pinned llama.cpp path.
set -u
cd /home/rhy/strata-fleet/repos/spaced-0.8b || exit 1
rm -f work/DONE_S01C_DOWNSTREAM work/S01C_DOWNSTREAM_FAILED
fail() { echo "$1" > work/S01C_DOWNSTREAM_FAILED; echo "FAILED: $1"; exit 1; }

# 1. wait for the training merge to finish (or the trainer to die)
while :; do
  grep -q "merged model ->" work/train-lora3.log 2>/dev/null && break
  grep -qE "Traceback|FATAL" work/train-lora3.log 2>/dev/null && fail trainer_died
  sleep 30
done
sleep 5

# 2. convert + quantise (pinned llama.cpp: work/llama.cpp b10380)
work/venv/bin/python work/llama.cpp.hist/convert_hf_to_gguf.py work/merged-lora3 \
  --outfile work/spaced-0.8b-lora3-f16.gguf --outtype f16 > work/lora3-convert.log 2>&1 \
  || fail convert_failed
work/llama.cpp.hist/build/bin/llama-quantize work/spaced-0.8b-lora3-f16.gguf \
  work/spaced-0.8b-lora3-Q4_K_M.gguf Q4_K_M > work/lora3-quantize.log 2>&1 \
  || fail quantize_failed

# 3. the model: z06's own Modelfile (restored from git history to
#    work/Modelfile.lora.fromhistory) with the lora3 GGUF as FROM
sed -e "s|^FROM .*|FROM $PWD/work/spaced-0.8b-lora3-Q4_K_M.gguf|" \
    work/Modelfile.lora.fromhistory > work/Modelfile.lora \
  || fail modelfile_failed
ollama create spaced:0.8b-lora3 -f work/Modelfile.lora > work/lora3-create.log 2>&1 \
  || fail create_failed

# 4. full 260-item eval, convo-system modelfile (same as every baseline row)
python3 eval/run.py --model spaced:0.8b-lora3 --convo-system modelfile \
  > work/s01c-lora3-eval.log 2>&1 || fail eval_failed

echo DONE_S01C_DOWNSTREAM > work/DONE_S01C_DOWNSTREAM
echo "s01c downstream done"
