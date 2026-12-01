#!/bin/bash
# task s01 downstream: after the LoRA2 merge finishes, convert+quantise+create
# spaced:0.8b-lora2 and run the eval. Mirrors z06's pinned llama.cpp path.
cd /home/rhy/strata-fleet/repos/spaced-0.8b || exit 1
rm -f work/DONE_S01_DOWNSTREAM work/S01_DOWNSTREAM_FAILED

# 1. wait for the training merge to finish (or the trainer to die)
while :; do
  if grep -q "merged model ->" work/train-lora2.log 2>/dev/null; then break; fi
  if grep -qE "Traceback|FATAL|MEMORY GUARD" work/train-lora2.log 2>/dev/null; then
     echo "trainer errored" > work/S01_DOWNSTREAM_FAILED; exit 1; fi
  sleep 20
done
sleep 5

# 2. convert + quantise (pinned llama.cpp = work/llama.cpp -> llama.cpp.hist b10380)
work/venv/bin/python work/llama.cpp/convert_hf_to_gguf.py work/merged-lora2 \
  --outfile work/spaced-0.8b-lora2-f16.gguf --outtype f16 > work/lora2-convert.log 2>&1 || \
  { echo convert_failed > work/S01_DOWNSTREAM_FAILED; exit 1; }
work/llama.cpp/build/bin/llama-quantize work/spaced-0.8b-lora2-f16.gguf \
  work/spaced-0.8b-lora2-Q4_K_M.gguf Q4_K_M > work/lora2-quantize.log 2>&1 || \
  { echo quantize_failed > work/S01_DOWNSTREAM_FAILED; exit 1; }

# 3. create the model
ollama create spaced:0.8b-lora2 -f work/Modelfile.lora2 > work/lora2-create.log 2>&1 || \
  { echo create_failed > work/S01_DOWNSTREAM_FAILED; exit 1; }

# 4. full eval (260 items) + halves, convo-system modelfile
python3 eval/run.py --model spaced:0.8b-lora2 --convo-system modelfile > work/s01-lora2-full.log 2>&1 || \
  { echo eval_failed > work/S01_DOWNSTREAM_FAILED; exit 1; }

echo DONE_S01_DOWNSTREAM > work/DONE_S01_DOWNSTREAM
