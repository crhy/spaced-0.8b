#!/bin/bash
# task s03 downstream: after the db-query LoRA merge finishes, convert + quantise
# Q4_K_M, build work/Modelfile.db (release SYSTEM + DB_RULE + num_gpu 0) and
# create spaced:0.8b-db. Mirrors scripts/s01d_downstream.sh; llama.cpp stays
# pinned at work/llama.cpp.hist (b10380). The measurements are the gate's job
# (scripts/s03_gate.sh -> eval/run_db.py), so this script stops at creation
# plus one smoke chat.
set -u
cd /home/rhy/strata-fleet/repos/spaced-0.8b || exit 1
rm -f work/DONE_S03_DOWNSTREAM work/S03_DOWNSTREAM_FAILED
fail() { echo "$1" > work/S03_DOWNSTREAM_FAILED; echo "FAILED: $1"; exit 1; }

# 1. wait for the training merge to finish (or the trainer to die)
while :; do
  grep -q "merged model ->" work/train-db.log 2>/dev/null && break
  grep -qE "Traceback|FATAL|MEMORY GUARD" work/train-db.log 2>/dev/null && fail trainer_died
  sleep 30
done
sleep 5

# 2. convert + quantise (pinned llama.cpp: work/llama.cpp.hist b10380)
work/venv/bin/python work/llama.cpp.hist/convert_hf_to_gguf.py work/merged-db \
  --outfile work/spaced-0.8b-db-f16.gguf --outtype f16 > work/db-convert.log 2>&1 \
  || fail convert_failed
work/llama.cpp.hist/build/bin/llama-quantize work/spaced-0.8b-db-f16.gguf \
  work/spaced-0.8b-db-Q4_K_M.gguf Q4_K_M > work/db-quantize.log 2>&1 \
  || fail quantize_failed

# 3. the model: release Modelfile + DB_RULE + num_gpu 0, s03 GGUF as FROM
python3 scripts/s03_modelfile.py > work/db-modelfile.log 2>&1 || fail modelfile_failed
ollama create spaced:0.8b-db -f work/Modelfile.db > work/db-create.log 2>&1 \
  || fail create_failed

# 4. smoke: the model loads on CPU and answers one stored-fact question
curl -s http://127.0.0.1:11434/api/chat \
  -d '{"model":"spaced:0.8b-db","messages":[{"role":"user","content":"Where was Marie Curie born?"}],"stream":false,"think":false}' \
  > work/db-smoke.json 2>&1 || fail smoke_failed
grep -q '"error"' work/db-smoke.json && fail smoke_error
python3 -c "import json; print(json.load(open('work/db-smoke.json'))['message']['content'])" \
  >> work/db-smoke.log 2>&1 || fail smoke_parse
grep -q '"done":true\|"done": true' work/db-smoke.json || fail smoke_no_done

echo DONE_S03_DOWNSTREAM > work/DONE_S03_DOWNSTREAM
echo "s03 downstream done"