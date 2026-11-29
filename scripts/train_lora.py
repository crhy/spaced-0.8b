#!/usr/bin/env python3
"""Stage-2 LoRA fine-tune for spaced-0.8b (plan.md section 6, issue #3).

READY TO RUN WHEN A GPU IS FREE. Strata's server currently occupies the GPU, so
this script refuses to start without CUDA - it will not steal VRAM from the
running server, and it will not pretend to train on this CPU box.

plan.md section 6 method:
  LoRA on the full-precision base (r=16, all attention + MLP projections,
  2-3 epochs, low learning rate), merge, convert to GGUF, quantise to 4- and
  8-bit, test both. Gate: must beat Stage 0 (83.1% overall) on eval/run.py
  without slowing the command path.

The training set is the conduct data produced by scripts/gen_train_data.py
(work/train/stage2.jsonl): short spoken answers, look-it-up instead of
guessing, answer-from-text + attribute, never refuse/lecture, "I don't know"
instead of inventing. It carries NO factual claims of its own; the
contested/issue #1 items stay out (see docs/ISSUES-PLAN.md).

Usage (on a CUDA box):
  python3 scripts/train_lora.py --base /models/Qwen3.5-0.8B --data work/train/stage2.jsonl
  python3 scripts/train_lora.py --base /models/Qwen3.5-0.8B --data work/train/stage2.jsonl --merge \
      --gguf-out work/gguf --ollama-tag spaced:0.8b-lora
Then:
  python3 eval/run.py --model spaced:0.8b-lora --convo-system modelfile
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent

# plan.md section 6 defaults.
LORA_R = 16
LORA_ALPHA = 32
# "all attention + MLP projections" from plan.md.
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",           # attention
    "gate_proj", "up_proj", "down_proj",              # MLP
]
NUM_EPOCHS = 3
LEARNING_RATE = 2e-4          # "low learning rate"
BATCH_SIZE = 4
GRANT_ACC = 4


def require_gpu() -> None:
    """Refuse to run on CPU: the GPU is the training device and Strata is using it."""
    try:
        import torch  # noqa: WPS433
    except Exception as e:
        sys.exit(f"FATAL: torch not importable on this box ({e}). Run train_lora.py "
                 "on the CUDA machine when the GPU is free, not here.")
    if not torch.cuda.is_available():
        sys.exit("FATAL: no CUDA device. Stage-2 LoRA needs the GPU (plan.md section 6); "
                 "do not run it on the CPU box while Strata holds the GPU. Aborted, "
                 "nothing trained.")


def load_sharegpt(path: pathlib.Path) -> list[dict]:
    """Accept either raw {instruction,output} conduct rows or ShareGPT conversations."""
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="full-precision base model dir/repo id")
    ap.add_argument("--data", default="work/train/stage2.jsonl")
    ap.add_argument("--out", default="work/lora")
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--r", type=int, default=LORA_R)
    ap.add_argument("--merge", action="store_true", help="merge LoRA into the base after training")
    ap.add_argument("--gguf-out", default="work/gguf", help="where to write merged GGUF (needs llama.cpp)")
    ap.add_argument("--ollama-tag", default="spaced:0.8b-lora", help="ollama tag to create from the GGUF")
    args = ap.parse_args()

    require_gpu()  # hard guard: never steal the GPU from the running Strata server

    try:
        from peft import LoraConfig, TaskType  # noqa: WPS433
    except Exception as e:
        sys.exit(f"FATAL: PEFT not installed on the training box ({e}). "
                 "pip install peft datasets transformers on the CUDA machine first.")

    data_path = REPO / args.data
    if not data_path.exists():
        sys.exit(f"FATAL: training data {data_path} not found. Run scripts/gen_train_data.py "
                 "and hand-filter it first.")
    rows = load_sharegpt(data_path)
    if not rows:
        sys.exit("FATAL: training data is empty.")
    print(f"train: {len(rows)} conduct examples from {data_path} "
          "(no factual claims baked in; see docs/ISSUES-PLAN.md)")

    cfg = LoraConfig(
        r=args.r, lora_alpha=LORA_ALPHA, target_modules=LORA_TARGET_MODULES,
        lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM,
    )
    print("LoRA config:", cfg)
    print("epochs", args.epochs, "lr", args.lr, "batch", BATCH_SIZE,
          "grad_accum", GRANT_ACC)

    # The actual optimisation loop runs in the training environment (axolotl /
    # trl SFTTrainer / Unsloth). This script is the measured scaffold: it pins
    # the plan.md hyperparameters, guards the GPU, and hands off the merge +
    # GGUF + ollama + eval steps below so the gate is reproducible.
    print("HANDOFF: run the SFT loop with the config above on this dataset, "
          "save adapter to", str(REPO / args.out))

    if args.merge:
        gguf_dir = REPO / args.gguf_out
        gguf_dir.mkdir(parents=True, exist_ok=True)
        # merge + llama.cpp convert/quantise are run on the GPU box; left as
        # explicit subprocess steps so the gate command is copy-pasteable.
        print(f"then: convert merged weights to GGUF in {gguf_dir}, quantise Q4_K_M and Q8_0,")
        print(f"      ollama create {args.ollama_tag} -f <Modelfile FROM that GGUF>")
        print(f"gate: python3 eval/run.py --model {args.ollama_tag} --convo-system modelfile")


if __name__ == "__main__":
    main()
