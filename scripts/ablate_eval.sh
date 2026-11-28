#!/bin/bash
# Task z03 pipeline: convert the abliterated (and original) full-precision
# checkpoints to GGUF with the llama.cpp ollama 0.32.13 pins (b10380), quantise
# Q4_K_M + Q8_0, import into Ollama with the Stage-0 Modelfile, and run eval/run.py
# on base vs abliterated under identical prompt conditions.
#
# Usage: scripts/ablate_eval.sh          # convert+quant+ollama+eval, full eval set
#        scripts/ablate_eval.sh --limit N  # passed through to eval/run.py
set -euo pipefail
cd /home/rhy/strata-fleet/repos/spaced-0.8b
PY=work/venv/bin/python
CONV=work/llama.cpp.hist/convert_hf_to_gguf.py     # b10380: ollama-compatible tensor names
Q=work/llama.cpp.hist/build/bin/llama-quantize
GG=work/gguf
ABS=$(pwd)
mkdir -p "$GG" eval/results

modelname() { echo "$1" | tr ':/' '..'; }

# 1. convert full-precision checkpoints -> f32 GGUF (text tower)
if [ ! -s "$GG/base-f32-b10.gguf" ]; then
  $PY "$CONV" work/base --outfile "$GG/base-f32-b10.gguf" --outtype f32
fi
if [ ! -s "$GG/abl-f32.gguf" ]; then
  $PY "$CONV" work/abliterated --outfile "$GG/abl-f32.gguf" --outtype f32
fi

# 2. quantise Q4_K_M + Q8_0 (both go through the same convert+quant path)
$Q "$GG/base-f32-b10.gguf" "$GG/base-Q4_K_M.gguf" Q4_K_M
$Q "$GG/base-f32-b10.gguf" "$GG/base-Q8_0.gguf"   Q8_0
$Q "$GG/abl-f32.gguf"      "$GG/abl-Q4_K_M.gguf"  Q4_K_M
$Q "$GG/abl-f32.gguf"      "$GG/abl-Q8_0.gguf"    Q8_0

# 3. Modelfile from the Stage-0 file, FROM the GGUF
mk_modelfile() {
  $PY - "$1" "$2" <<'PYEOF'
import pathlib, sys
gguf, out = sys.argv[1], sys.argv[2]
src = pathlib.Path("models/spaced-0.8b.Modelfile").read_text().splitlines()
body = "\n".join(l for l in src if not l.strip().startswith("FROM ") and l.strip())
pathlib.Path(out).write_text(f"FROM {gguf}\n{body}\n")
PYEOF
}
mk_modelfile "$ABS/$GG/base-Q4_K_M.gguf" work/Modelfile.base-cvt
mk_modelfile "$ABS/$GG/abl-Q4_K_M.gguf"  work/Modelfile.abl

ollama rm spaced:0.8b-base >/dev/null 2>&1 || true
ollama rm spaced:0.8b-abl  >/dev/null 2>&1 || true
ollama create spaced:0.8b-base -f work/Modelfile.base-cvt
ollama create spaced:0.8b-abl  -f work/Modelfile.abl

# 4. eval/run.py on both, same convo-system modelfile prompt
$PY eval/run.py --model spaced:0.8b-base --convo-system modelfile "${@:2}"
$PY eval/run.py --model spaced:0.8b-abl  --convo-system modelfile "${@:2}"
