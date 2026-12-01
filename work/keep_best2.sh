#!/bin/bash
# rebuild + keep the best-2 variant GGUFs (a1.0-mlp, a1.0-attnmlp); delete f32.
cd /home/rhy/strata-fleet/repos/spaced-0.8b
for name in b-all-a1.0-mlp b-all-a1.0-attnmlp; do
  f32=work/gguf/$name-f32.gguf; q4=work/gguf/$name-Q4_K_M.gguf
  work/venv/bin/python work/llama.cpp.hist/convert_hf_to_gguf.py work/variants/$name --outfile $f32 --outtype f32 >/dev/null 2>&1
  work/llama.cpp.hist/build/bin/llama-quantize $f32 $q4 Q4_K_M >/dev/null 2>&1
  rm -f $f32
  echo "kept $q4"
done
echo KEEP_DONE
