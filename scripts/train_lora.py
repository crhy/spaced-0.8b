#!/usr/bin/env python3
"""Stage-2 LoRA fine-tune for spaced-0.8b (plan.md section 6, issue #3; task z06).

Runs on the CPU box: both GPUs are held by the Strata server and we never stop
it or load anything onto it (fleet rule + task z06). The old version of this
script refused to start without CUDA; z06 explicitly schedules the LoRA run on
CPU with threads = nproc - 4, in the background, polling for progress.

plan.md section 6 method, unchanged:
  LoRA on the base weights (r=16, all attention + MLP projections, low learning
  rate, 2 epochs per task z06), merge, convert to GGUF, quantise Q4_K_M,
  ollama create, then eval/run.py. Base = z04's best measured abliterated
  weights (all layers, alpha 1.0, embed+MLP): work/variants/b-all-a1.0-mlp.

Data: work/train.jsonl rows {"group","system","prompt","snippets","gold"} from
scripts/gen_stage2_data.py (Strata teacher, filtered by eval/run.py's checks,
never eval/testset.jsonl items).

Usage:
  work/venv/bin/python scripts/train_lora.py \
      --base work/variants/b-all-a1.0-mlp --data work/train.jsonl \
      --epochs 2 --lr 1e-4 --r 16 --out work/lora --merged work/merged-lora
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent

# plan.md section 6 hyperparameters (2 epochs + low LR per task z06).
LORA_R = 16
LORA_ALPHA = 32
# "all attention + MLP projections": matches the full-attention blocks'
# q/k/v/o and every block's MLP gate/up/down inside the language tower.
LORA_TARGET_RE = (r"model\.language_model\.layers\.\d+\."
                  r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
                  r"mlp\.(?:gate_proj|up_proj|down_proj))")
NUM_EPOCHS = 2
LEARNING_RATE = 1e-4
MICRO_TOKENS = 2048          # token budget per micro-batch (length-bucketed)
GRAD_ACCUM = 8               # micro-batches per optimizer step
WARMUP_FRAC = 0.03
SEED = 1337


def cpu_threads() -> int:
    return max(1, (os.cpu_count() or 8) - 4)   # task: nproc - 4


def load_rows(path: pathlib.Path) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if r.get("prompt") and r.get("gold")]


def user_message(row) -> str:
    """Same message shape as eval/run.py user_message: snippets then Question."""
    msg = row["prompt"]
    if row.get("snippets"):
        msg = "\n\n".join(row["snippets"]) + "\n\nQuestion: " + msg
    return msg


def encode(tok, row):
    """Tokenise one conduct example; labels mask all but the assistant turn."""
    msgs = [{"role": "system", "content": row["system"]},
            {"role": "user", "content": user_message(row)},
            {"role": "assistant", "content": row["gold"]}]
    full_txt = tok.apply_chat_template(msgs, tokenize=False)
    prompt_txt = tok.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
    ids = tok(full_txt, add_special_tokens=False, return_tensors="pt").input_ids.reshape(-1)
    p = tok(prompt_txt, add_special_tokens=False, return_tensors="pt").input_ids.reshape(-1)
    if len(p) >= len(ids) or not (ids[:len(p)] == p).all():
        return None
    labels = ids.clone()
    labels[:len(p)] = -100
    return {"ids": ids, "labels": labels, "n": len(ids)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="work/variants/b-all-a1.0-mlp")
    ap.add_argument("--data", default="work/train.jsonl")
    ap.add_argument("--out", default="work/lora", help="adapter output dir")
    ap.add_argument("--merged", default="work/merged-lora", help="merged model dir")
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--r", type=int, default=LORA_R)
    ap.add_argument("--limit", type=int, default=0, help="cap examples (smoke)")
    ap.add_argument("--merge", action="store_true", help="merge + save after training")
    args = ap.parse_args()

    if os.environ.get("SPACED_ALLOW_GPU", "") != "1":
        try:
            import torch
            if torch.cuda.is_available():
                print("note: CUDA present but not used; Strata holds the GPUs (train on CPU)",
                      file=sys.stderr)
        except Exception:
            pass

    import torch
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(cpu_threads())
    print(f"torch {torch.__version__} threads={torch.get_num_threads()} (nproc-4)", flush=True)

    from peft import LoraConfig, get_peft_model, TaskType
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    data_path = REPO / args.data
    if not data_path.exists():
        sys.exit(f"FATAL: training data {data_path} not found. Run scripts/gen_stage2_data.py first.")
    rows = load_rows(data_path)
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        sys.exit("FATAL: training data is empty.")
    print(f"train: {len(rows)} conduct examples from {data_path}", flush=True)

    base = REPO / args.base
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16,
                                                        low_cpu_mem_usage=True)
    tok = AutoTokenizer.from_pretrained(base)
    cfg = LoraConfig(r=args.r, lora_alpha=LORA_ALPHA, lora_dropout=0.05, bias="none",
                     task_type=TaskType.CAUSAL_LM, target_modules=LORA_TARGET_RE)
    model = get_peft_model(model, cfg)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"loaded+peft in {time.time()-t0:.0f}s; trainable {sum(p.numel() for p in trainable)}",
          flush=True)

    # pre-tokenise (CPU, cheap) and length-bucket
    t0 = time.time()
    enc = []
    for r in rows:
        e = encode(tok, r)
        if e:
            e["group"] = r.get("group", "?")
            enc.append(e)
    print(f"tokenised {len(enc)}/{len(rows)} in {time.time()-t0:.0f}s; "
          f"median len {sorted(x['n'] for x in enc)[len(enc)//2]}", flush=True)

    def batches(order):
        i = 0
        while i < len(order):
            start = i
            budget = 0
            while i < len(order) and (budget + enc[order[i]]["n"] <= MICRO_TOKENS or i == start):
                budget += enc[order[i]]["n"]
                i += 1
            yield [enc[order[j]] for j in range(start, i)]

    microbatches0 = list(batches(list(range(len(enc)))))
    steps_per_epoch = math.ceil(len(microbatches0) / GRAD_ACCUM)
    total_steps = int(steps_per_epoch * args.epochs)
    warm = max(1, int(total_steps * WARMUP_FRAC))

    def lr_at(step):
        if step < warm:
            return args.lr * step / warm
        p = (step - warm) / max(1, total_steps - warm)
        return args.lr * 0.5 * (1 + math.cos(math.pi * p))

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    step = 0
    t0 = time.time()
    losses = []
    for epoch in range(args.epochs):
        order = list(range(len(enc)))
        random.Random(SEED + epoch).shuffle(order)      # shuffle within length ties
        order.sort(key=lambda i: enc[i]["n"])           # length buckets, shuffled within
        micro = 0
        opt.zero_grad(set_to_none=True)
        for batch in batches(order):
            B = len(batch)
            L = max(b["n"] for b in batch)
            ids = torch.full((B, L), tok.pad_token_id or 0, dtype=torch.long)
            lab = torch.full((B, L), -100, dtype=torch.long)
            att = torch.zeros((B, L), dtype=torch.long)
            for j, b in enumerate(batch):
                ids[j, :b["n"]] = b["ids"]
                lab[j, :b["n"]] = b["labels"]
                att[j, :b["n"]] = 1
            out = model(input_ids=ids, attention_mask=att, labels=lab)
            (out.loss / GRAD_ACCUM).backward()
            losses.append(out.loss.item())
            micro += 1
            if micro % GRAD_ACCUM == 0:
                for p in trainable:
                    if p.grad is not None:
                        torch.nn.utils.clip_grad_norm_([p], 1.0)
                for pg in opt.param_groups:
                    pg["lr"] = lr_at(step)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                el = time.time() - t0
                toks = sum(x["n"] for x in enc) * (epoch + step / steps_per_epoch)
                print(f"epoch {epoch} step {step}/{int(steps_per_epoch)} "
                      f"loss {out.loss.item():.3f} lr {lr_at(step):.2e} "
                      f"{toks/el:.0f} tok/s {el/60:.0f}m", flush=True)
        print(f"epoch {epoch} done mean loss "
              f"{sum(losses[-8:])/max(1,len(losses[-8:])):.3f} elapsed {(time.time()-t0)/60:.0f}m",
              flush=True)
        # checkpoint the adapter each epoch so a killed run keeps progress
        outdir = REPO / args.out
        outdir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(outdir)
        (outdir / "losses.json").write_text(json.dumps(losses[-200:]))

    outdir = REPO / args.out
    model.save_pretrained(outdir)
    print(f"adapter saved -> {outdir}; mean last loss "
          f"{sum(losses[-10:])/len(losses[-10:]):.3f}", flush=True)

    if args.merge:
        print("merging LoRA into base ...", flush=True)
        merged = model.merge_and_unload()
        mdir = REPO / args.merged
        merged.save_pretrained(mdir, safe_serialization=False)
        tok.save_pretrained(mdir)
        (mdir / "chat_template.jinja").write_text(
            (REPO / args.base / "chat_template.jinja").read_text(encoding="utf-8"))
        print(f"merged model -> {mdir}", flush=True)


if __name__ == "__main__":
    main()
