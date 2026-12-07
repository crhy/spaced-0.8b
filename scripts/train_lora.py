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
scripts/gen_train_data.py (Strata teacher, filtered by eval/run.py's checks,
never eval/testset.jsonl items).

Task s03 adds --db-tokens: the two LMLM query tokens (<|db_retrieve|>,
<|/db|>) are added to the tokenizer, the embeddings are resized (lm_head is
untied, so it is resized and LoRA-covered too; the new rows start at the mean
of the old ones), and rows carrying a "value"/"value_span" get the VALUE tokens
masked out of the loss (-100) so facts live in the DB, not the weights.
--max-length raises the token cap for the longer db rows (default 256).

Usage:
  work/venv/bin/python scripts/train_lora.py \
      --base work/variants/b-all-a1.0-mlp --data work/train.jsonl \
      --epochs 2 --lr 2e-5 --r 16 --out work/lora --merged work/merged-lora
"""
from __future__ import annotations

import argparse
import json
import gc
import math
import os
import pathlib
import random
import re
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent

# plan.md section 6 hyperparameters (2 epochs + low LR per task z06).
LORA_R = 16
LORA_ALPHA = 32
# Qwen3.5-0.8B alternates linear-attention and full-attention blocks. Target
# every language attention projection plus every language MLP projection.
LORA_TARGET_RE = (r"model\.language_model\.layers\.\d+\."
                  r"(?:linear_attn\.(?:out_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a)|"
                  r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
                  r"mlp\.(?:gate_proj|up_proj|down_proj))")
# Task s03 (--db-tokens): the two LMLM query tokens, and the extra LoRA target.
# embed_tokens is an nn.Embedding (peft cannot wrap it; its new rows are
# mean-initialised and frozen); lm_head is the untied nn.Linear that decides
# what gets emitted, so it IS LoRA-covered and the new token rows can learn.
DB_TOKENS = ["<|db_retrieve|>", "<|/db|>"]
DB_LORA_TARGET_RE = LORA_TARGET_RE + r"|lm_head"
NUM_EPOCHS = 2
LEARNING_RATE = 2e-5
MAX_LENGTH = 256
GRAD_ACCUM = 8
WARMUP_FRAC = 0.03
SEED = 1337
MIN_AVAILABLE_GIB = 5.0
MAX_PROCESS_GIB = 12.0
CHECKPOINT_STEPS = 50

PLANNER_TRAIN_SYS = (
    "You are Voxa's desktop planner. Reply with only one JSON object: "
    '{"steps":[{"tool":"name","args":{"arg":"value"}}],"say":"short sentence"}. '
    "Use 1-6 ordered steps and only these tools: open_app, close_app, close_window, "
    "close_yourself, open_site, open_url, open_file, open_folder, open_notes, press_button, "
    "press_key, type_text, play_music, play_radio, play_video, play_youtube, search_youtube, "
    "search_web, web_search, find_file, install_app, uninstall_app, update_system, calculate, "
    "set_reminder, set_timer, set_location, system_volume, scroll, minimize_all, minimize_app, "
    "maximize_app, take_screenshot."
)


def cpu_threads() -> int:
    return max(1, (os.cpu_count() or 8) - 4)   # task: nproc - 4


def memory_gib() -> tuple[float, float]:
    """Return (host available, this-process RSS) without allocating memory."""
    mem = {}
    for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
        key, value, *_ = line.replace(":", "").split()
        mem[key] = int(value)
    status = {}
    for line in pathlib.Path("/proc/self/status").read_text().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            status[key] = value.strip()
    available = mem["MemAvailable"] / 1024 / 1024
    rss = int(status["VmRSS"].split()[0]) / 1024 / 1024
    return available, rss


def load_rows(path: pathlib.Path) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if r.get("prompt") and r.get("gold")]


def user_message(row) -> str:
    """Same message shape as eval/run.py user_message: snippets then Question."""
    msg = row["prompt"]
    if row.get("snippets"):
        msg = "\n\n".join(row["snippets"]) + "\n\nQuestion: " + msg
    return msg


def training_system(row: dict) -> str:
    return PLANNER_TRAIN_SYS if row.get("group") in ("commands", "spaced") else row["system"]


def mask_offsets(offsets, span):
    """Token indices whose character span overlaps (start, end). Pure and
    testable: `offsets` is the tokenizer's offset_mapping, `span` the value's
    character range inside the tokenised text."""
    s, e = span
    return [i for i, (ts, te) in enumerate(offsets) if ts < e and te > s]


def value_char_span(row):
    """(start, end) of the value inside row["gold"], or None when absent."""
    value = row.get("value")
    if value is None:
        return None
    span = row.get("value_span")
    if span and len(span) == 2 and row["gold"][span[0]:span[1]] == value:
        return (int(span[0]), int(span[1]))
    idx = row["gold"].find(value)
    return (idx, idx + len(value)) if idx >= 0 else None


def encode(tok, row, max_length=MAX_LENGTH):
    """Tokenise one conduct example; labels mask all but the assistant turn.

    Task s03: a row carrying "value" is a db example - the VALUE tokens are
    masked (-100) so the model is never supervised to predict a stored fact
    (LMLM: facts live in the DB, not the weights). A value that cannot be
    located exactly drops the row: an unmasked value would teach memorisation.
    """
    msgs = [{"role": "system", "content": training_system(row)},
            {"role": "user", "content": user_message(row)},
            {"role": "assistant", "content": row["gold"]}]
    full_txt = tok.apply_chat_template(msgs, tokenize=False)
    prompt_txt = tok.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
    enc = tok(full_txt, add_special_tokens=False, return_tensors="pt",
              return_offsets_mapping=True)
    ids = enc["input_ids"].reshape(-1)
    om = enc.get("offset_mapping")
    if om is not None:
        offsets_rows = om.tolist() if hasattr(om, "tolist") else list(om)
        if offsets_rows and isinstance(offsets_rows[0], (list, tuple)):
            offsets_rows = offsets_rows[0]
        offsets = [tuple(o) for o in offsets_rows]
    else:
        offsets = []
    p = tok(prompt_txt, add_special_tokens=False, return_tensors="pt")["input_ids"].reshape(-1)
    if len(ids) > max_length or len(p) >= len(ids) or not (ids[:len(p)] == p).all():
        return None
    labels = ids.clone()
    labels[:len(p)] = -100
    if row.get("value") is not None:
        span = value_char_span(row)
        if span is None or not offsets or not full_txt.startswith(prompt_txt):
            return None
        s = len(prompt_txt) + span[0]
        e = len(prompt_txt) + span[1]
        masked = mask_offsets(offsets, (s, e))
        if not masked:
            return None
        for i in masked:
            labels[i] = -100
    return {"ids": ids, "labels": labels, "n": len(ids)}


def preserve_mtp_tensors(base: pathlib.Path, merged_dir: pathlib.Path, torch) -> int:
    """Append Qwen3.5's converter-required MTP tensors after HF merging.

    Transformers' conditional-generation runtime does not instantiate the MTP
    auxiliary block, so ``save_pretrained`` silently omits it. llama.cpp still
    describes that block in GGUF metadata and Ollama consequently refuses the
    incomplete model. LoRA never targets MTP, so copying those tensors unchanged
    from the abliterated base is both correct and much cheaper than loading a
    second full checkpoint.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    main = merged_dir / "model.safetensors"
    if not main.exists():
        raise RuntimeError(f"expected one merged safetensors file at {main}")
    with safe_open(main, framework="pt", device="cpu") as handle:
        main_keys = list(handle.keys())
    present = set(main_keys)
    mtp = {}
    for source in sorted(base.glob("model*.safetensors")):
        with safe_open(source, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.startswith("mtp.") and key not in present:
                    mtp[key] = handle.get_tensor(key).to(dtype=torch.bfloat16).contiguous()
    if not mtp:
        return 0

    main_shard = merged_dir / "model-00001-of-00002.safetensors"
    mtp_shard = merged_dir / "model-00002-of-00002.safetensors"
    main.replace(main_shard)
    save_file(mtp, mtp_shard, metadata={"format": "pt"})
    weight_map = {key: main_shard.name for key in main_keys}
    weight_map.update({key: mtp_shard.name for key in mtp})
    index = {
        "metadata": {"total_size": main_shard.stat().st_size + mtp_shard.stat().st_size},
        "weight_map": weight_map,
    }
    (merged_dir / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2) + "\n", encoding="utf-8"
    )
    return len(mtp)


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
    ap.add_argument("--db-tokens", action="store_true",
                    help="add the LMLM query tokens (<|db_retrieve|>, <|/db|>), "
                         "resize embeddings (mean-init new rows), LoRA lm_head")
    ap.add_argument("--max-length", type=int, default=MAX_LENGTH,
                    help="token cap per example (db rows are longer than 256)")
    ap.add_argument("--min-available-gib", type=float, default=MIN_AVAILABLE_GIB)
    ap.add_argument("--max-process-gib", type=float, default=MAX_PROCESS_GIB)
    args = ap.parse_args()

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible not in (None, "", "-1"):
        sys.exit("FATAL: CUDA_VISIBLE_DEVICES exposes a GPU; refusing because Strata owns both GPUs")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch
    if torch.cuda.is_available():
        sys.exit("FATAL: a CUDA device is visible after masking; refusing to train")
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(cpu_threads())
    print(f"torch {torch.__version__} threads={torch.get_num_threads()} (nproc-4)", flush=True)

    from peft import LoraConfig, PeftModel, get_peft_model, TaskType
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    data_path = REPO / args.data
    if not data_path.exists():
        sys.exit(f"FATAL: training data {data_path} not found. Run scripts/gen_train_data.py first.")
    rows = load_rows(data_path)
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        sys.exit("FATAL: training data is empty.")
    print(f"train: {len(rows)} conduct examples from {data_path}", flush=True)

    base = REPO / args.base
    outdir = REPO / args.out
    state_path = outdir / "trainer-state.pt"
    available, rss = memory_gib()
    if available < args.min_available_gib:
        sys.exit(f"FATAL: only {available:.1f} GiB available before load; need "
                 f"{args.min_available_gib:.1f} GiB")
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16,
                                                        low_cpu_mem_usage=True)
    tok = AutoTokenizer.from_pretrained(base)
    target_re = LORA_TARGET_RE
    if args.db_tokens:
        tok.add_special_tokens({"additional_special_tokens": DB_TOKENS})
        new_ids = [tok.convert_tokens_to_ids(t) for t in DB_TOKENS]
        in_emb = model.get_input_embeddings()
        out_emb = model.get_output_embeddings()
        in_mean = in_emb.weight.data.mean(dim=0).clone()
        out_mean = out_emb.weight.data.mean(dim=0).clone() if out_emb is not None else None
        model.resize_token_embeddings(len(tok))
        in_emb = model.get_input_embeddings()
        out_emb = model.get_output_embeddings()
        if in_emb.weight.shape[0] != len(tok):
            sys.exit("FATAL: input embeddings were not resized to the new vocab")
        if out_emb is not None and out_emb.weight.shape[0] != len(tok):
            # transformers left the untied head at the old vocab: resize by hand
            old_w = out_emb.weight.data
            new_w = torch.zeros(len(tok), old_w.shape[1], dtype=old_w.dtype)
            new_w[: old_w.shape[0]] = old_w
            out_emb.weight.data = new_w
        in_emb.weight.data[new_ids] = in_mean
        if out_emb is not None:
            out_emb.weight.data[new_ids] = out_mean
        target_re = DB_LORA_TARGET_RE
        print(f"db tokens {list(zip(DB_TOKENS, new_ids))}; vocab -> {len(tok)}; "
              f"new rows mean-initialised; lm_head LoRA-covered", flush=True)
    matched = [name for name, module in model.named_modules()
               if re.fullmatch(target_re, name) and isinstance(module, torch.nn.Linear)]
    layer_names = [name for name in matched if re.search(r"layers\.(\d+)\.", name)]
    layers = {int(re.search(r"layers\.(\d+)\.", name).group(1)) for name in layer_names}
    kinds = {"linear_attn" if ".linear_attn." in name else
             "self_attn" if ".self_attn." in name else "mlp" for name in matched}
    if layers != set(range(24)) or kinds != {"linear_attn", "self_attn", "mlp"}:
        sys.exit(f"FATAL: incomplete LoRA target coverage: layers={sorted(layers)} kinds={kinds}")
    cfg = LoraConfig(r=args.r, lora_alpha=LORA_ALPHA, lora_dropout=0.05, bias="none",
                     task_type=TaskType.CAUSAL_LM, target_modules=target_re)
    if state_path.exists():
        model = PeftModel.from_pretrained(model, outdir, is_trainable=True)
        print(f"resume adapter <- {outdir}", flush=True)
    else:
        model = get_peft_model(model, cfg)
    model.train()
    model.config.use_cache = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    if any(p.requires_grad for name, p in model.named_parameters() if "visual" in name):
        sys.exit("FATAL: vision tower unexpectedly trainable")
    print(f"loaded+peft in {time.time()-t0:.0f}s; trainable {sum(p.numel() for p in trainable)}",
          flush=True)
    print(f"targets={len(matched)} layers={len(layers)} kinds={sorted(kinds)} "
          f"available={available:.1f}GiB rss={rss:.1f}GiB", flush=True)

    # pre-tokenise (CPU, cheap) and length-bucket
    t0 = time.time()
    enc = []
    n_db = n_db_kept = 0
    for r in rows:
        is_db = r.get("value") is not None
        if is_db:
            n_db += 1
        e = encode(tok, r, args.max_length)
        if e:
            if is_db:
                n_db_kept += 1
            e["group"] = r.get("group", "?")
            enc.append(e)
    if not enc:
        sys.exit("FATAL: all rows failed tokenisation or exceeded max length")
    lengths = sorted(x["n"] for x in enc)
    print(f"tokenised {len(enc)}/{len(rows)} in {time.time()-t0:.0f}s; "
          f"median={lengths[len(lengths)//2]} max={lengths[-1]}", flush=True)
    if n_db:
        print(f"masked-value rows kept {n_db_kept}/{n_db}", flush=True)
        if n_db_kept < n_db:
            print(f"WARNING {n_db - n_db_kept} db rows dropped (unlocatable value "
                  f"or template mismatch); an unmasked value is never trained",
                  flush=True)

    steps_per_epoch = math.ceil(len(enc) / GRAD_ACCUM)
    total_steps = int(steps_per_epoch * args.epochs)
    warm = max(1, int(total_steps * WARMUP_FRAC))

    def lr_at(step):
        if step < warm:
            return args.lr * step / warm
        p = (step - warm) / max(1, total_steps - warm)
        return args.lr * 0.5 * (1 + math.cos(math.pi * p))

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    start_epoch = 0
    start_micro = 0
    step = 0
    losses = []
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        opt.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"])
        start_micro = int(state["next_micro"])
        step = int(state["step"])
        losses = list(state.get("losses", []))
        print(f"resume epoch={start_epoch} micro={start_micro} step={step}", flush=True)

    def save_checkpoint(epoch: int, next_micro: int) -> None:
        outdir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(outdir, safe_serialization=True)
        tmp = outdir / "trainer-state.pt.tmp"
        torch.save({"optimizer": opt.state_dict(), "epoch": epoch,
                    "next_micro": next_micro, "step": step,
                    "losses": losses[-200:]}, tmp)
        tmp.replace(state_path)

    def guard_memory(epoch: int, next_micro: int) -> None:
        available, rss = memory_gib()
        if available < args.min_available_gib or rss > args.max_process_gib:
            print(f"MEMORY GUARD: available={available:.1f}GiB rss={rss:.1f}GiB; checkpointing",
                  file=sys.stderr, flush=True)
            save_checkpoint(epoch, next_micro)
            raise SystemExit(75)

    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        order = list(range(len(enc)))
        random.Random(SEED + epoch).shuffle(order)
        first_micro = start_micro if epoch == start_epoch else 0
        accum = 0
        opt.zero_grad(set_to_none=True)
        for micro, idx in enumerate(order):
            if micro < first_micro:
                continue
            # If the guard trips partway through an accumulation window, the
            # pending gradients are not in the checkpoint. Resume from the
            # start of that window so no examples are silently skipped.
            guard_memory(epoch, max(first_micro, micro - accum))
            b = enc[idx]
            ids = b["ids"].unsqueeze(0)
            lab = b["labels"].unsqueeze(0)
            att = torch.ones_like(ids)
            out = model(input_ids=ids, attention_mask=att, labels=lab, use_cache=False)
            (out.loss / GRAD_ACCUM).backward()
            losses.append(out.loss.item())
            accum += 1
            last = micro + 1 == len(order)
            if accum == GRAD_ACCUM or last:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                for pg in opt.param_groups:
                    pg["lr"] = lr_at(step)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                accum = 0
                el = time.time() - t0
                completed = epoch * len(enc) + micro + 1
                toks = sum(x["n"] for x in enc[:micro + 1])
                print(f"epoch {epoch + 1}/{args.epochs} step {step}/{total_steps} "
                      f"loss {out.loss.item():.3f} lr {lr_at(step):.2e} "
                      f"{toks/max(el, .001):.1f} tok/s done={completed}/{args.epochs*len(enc)} "
                      f"available={memory_gib()[0]:.1f}GiB rss={memory_gib()[1]:.1f}GiB "
                      f"elapsed={el/60:.0f}m", flush=True)
                if step % CHECKPOINT_STEPS == 0:
                    save_checkpoint(epoch, micro + 1)
        print(f"epoch {epoch + 1} done mean loss "
              f"{sum(losses[-8:])/max(1,len(losses[-8:])):.3f} elapsed {(time.time()-t0)/60:.0f}m",
              flush=True)
        start_micro = 0
        save_checkpoint(epoch + 1, 0)

    model.save_pretrained(outdir, safe_serialization=True)
    (outdir / "losses.json").write_text(json.dumps(losses[-200:]))
    print(f"adapter saved -> {outdir}; mean last loss "
          f"{sum(losses[-10:])/len(losses[-10:]):.3f}", flush=True)

    if args.merge:
        print("merging LoRA into base ...", flush=True)
        del opt
        gc.collect()
        merged = model.merge_and_unload()
        mdir = REPO / args.merged
        mdir.mkdir(parents=True, exist_ok=True)
        # Avoid a stale index or shard being mistaken for this merge.
        for stale in [*mdir.glob("model*.safetensors"),
                      mdir / "model.safetensors.index.json"]:
            if stale.is_file():
                stale.unlink()
        merged.save_pretrained(mdir, safe_serialization=True, max_shard_size="5GB")
        mtp_count = preserve_mtp_tensors(base, mdir, torch)
        print(f"preserved {mtp_count} unchanged MTP tensors from base", flush=True)
        tok.save_pretrained(mdir)
        chat_template = REPO / args.base / "chat_template.jinja"
        if chat_template.exists():
            (mdir / "chat_template.jinja").write_text(chat_template.read_text(encoding="utf-8"))
        print(f"merged model -> {mdir}", flush=True)


if __name__ == "__main__":
    main()
