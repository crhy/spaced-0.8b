#!/usr/bin/env python3
"""Task z03: orthogonalise the refusal direction in the full-precision checkpoint
at the *safetensors* level, so every other tensor (the vision tower and the
multi-token-prediction `mtp.*` weights that become GGUF blk.24/nextn) is
preserved exactly and the result converts to the same qwen35 GGUF that Ollama
0.32.13 (llama.cpp b10380) loads.

The model-level scripts/abliterate.py `edit` already proved the weight edit equals
the hook intervention (max-logit diff 1.4e-05) and removed the direction (max
residual component 1.2e-07), but `model.save_pretrained` of the loaded VL model
dropped the `mtp.*`/`visual.*` tensors, so Ollama could not reload the model.
This script edits only the residual-writer tensors in place and writes every
tensor back.

It uses the direction block chosen by the sweep (work/abliterate-report.json) and
the per-block directions saved by the directions phase (work/directions.pt).
"""
from __future__ import annotations
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
BASE = WORK / "base"
OUT = WORK / "abliterated"
DIRS = WORK / "directions.pt"
REPORT = WORK / "abliterate-report.json"


def unit_project_embed(w, r):
    # [vocab, hidden]: hidden coordinates on columns -> remove r from each row vector
    return w - (w @ r).unsqueeze(-1) * r


def unit_project_linear(w, r):
    # nn.Linear [out, in]: hidden (residual) coordinates on rows
    return w - r[:, None] * (r @ w)[None, :]


def main():
    report = json.loads(REPORT.read_text())
    block = report["sweep"]["selected_block"]
    r = torch.load(DIRS, map_location="cpu")[block - 1].to(torch.float32)
    cfg = json.loads((BASE / "config.json").read_text())
    layer_types = cfg["text_config"]["layer_types"]
    n_layers = cfg["text_config"]["num_hidden_layers"]

    sd = load_file(str(BASE / "model.safetensors-00001-of-00001.safetensors"))
    sd = {k: v.to(torch.float32) for k, v in sd.items()}

    emb_key = "model.language_model.embed_tokens.weight"
    # Qwen ties the embedding to the classifier; preserve the ORIGINAL classifier
    # (untie) so editing the embedding-writer does not also rewrite the output head,
    # exactly as the walkthrough's edit_weights does, then edit the embedding.
    sd["lm_head.weight"] = sd[emb_key].clone()
    new_sd = dict(sd)
    new_sd[emb_key] = unit_project_embed(sd[emb_key], r)
    rec = [emb_key]
    worst = (0.0, emb_key)
    rem = (new_sd[emb_key] @ r).abs().max().item()
    worst = (rem, emb_key)

    for i in range(n_layers):
        prefix = f"model.language_model.layers.{i}"
        attn = "self_attn.o_proj" if layer_types[i] == "full_attention" else "linear_attn.out_proj"
        for key in (f"{prefix}.{attn}.weight", f"{prefix}.mlp.down_proj.weight"):
            w = sd[key]
            nw = unit_project_linear(w, r)
            new_sd[key] = nw
            rem = (r @ nw).abs().max().item()
            if rem > worst[0]:
                worst = (rem, key)
            rec.append(key)

    OUT.mkdir(parents=True, exist_ok=True)
    save_file(new_sd, str(OUT / "model.safetensors"), metadata={"format": "pt"})

    # patch config: un-tie the output head so the saved model carries lm_head.weight
    cfg2 = json.loads((BASE / "config.json").read_text())
    cfg2["tie_word_embeddings"] = False
    cfg2["text_config"]["tie_word_embeddings"] = False
    (OUT / "config.json").write_text(json.dumps(cfg2, indent=2))

    # carry over the non-weights files the converter / tokenizer need
    for name in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                 "chat_template.jinja", "generation_config.json", "special_tokens_map.json",
                 "preprocessor_config.json", "video_preprocessor_config.json"]:
        src = BASE / name
        if src.exists():
            shutil.copy2(src, OUT / name)
    if (BASE / "LICENSE").exists():
        shutil.copy2(BASE / "LICENSE", OUT / "LICENSE")

    out = {
        "selected_block": block,
        "n_writer_tensors": len(rec),
        "max_residual_component": worst[0],
        "worst_tensor": worst[1],
        "preserved_keys": len(new_sd),
        "preserved_mtp": any(k.startswith("mtp.") for k in new_sd),
        "preserved_visual": any(k.startswith("model.visual.") for k in new_sd),
        "untied_lm_head": "lm_head.weight" in new_sd,
    }
    report["edit"] = out
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
