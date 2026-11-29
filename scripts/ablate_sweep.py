#!/usr/bin/env python3
"""Task z04: sweep the parametric abliteration (band / alpha / matrices) against
the cost it imposes on the tool-call planner, and pick the best measured
trade-off. Builds on scripts/abliterate.py (parametric) and scripts/
ablate_edit_safetensors.py (safetensors-level edit that preserves mtp/visual).

For each variant it: applies the refusal-direction edit at the safetensors level,
runs the HF harmful-prompt refusal sweep on the edited full-precision model (the
model stays loaded once for the whole sweep), converts the variant to Q4_K_M with
the llama.cpp b10380 converter Ollama 0.32.13 pins, scores it with eval/run.py on
the Stage-0 spaced:0.8b prompt, records the row, and deletes the variant's
GGUFs/weights (the best 2 are rebuilt at the end). Everything on CPU.

Usage: work/venv/bin/python scripts/ablate_sweep.py            # full grid
       work/venv/bin/python scripts/ablate_sweep.py --smoke     # one tiny variant
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abliterate as A  # noqa: E402

ROOT = A.ROOT
WORK = A.WORK
BASE = A.BASE
VARIANTS = WORK / "variants"
GGUF = WORK / "gguf"
LLC = WORK / "llama.cpp.hist"
CONV = LLC / "convert_hf_to_gguf.py"
QBIN = LLC / "build" / "bin" / "llama-quantize"
PY = str(WORK / "venv" / "bin" / "python")
RESULTS = ROOT / "eval" / "results"
SWEEP_JSON = WORK / "sweep_variants.json"
O_LLM = "spaced-0.8b-"  # ollama tag prefix per variant

BANDS = ["all", "middle", "narrow"]
ALPHAS = [0.4, 0.6, 0.8, 1.0]
MATRIX_SETS = ["embed+mlp", "embed+attn+mlp"]  # z03 always edits the embedding
GRID = [(b, a, m) for b in BANDS for a in ALPHAS for m in MATRIX_SETS]


def short(band):
    return {"all": "all", "middle": "mid", "narrow": "nar"}[band]


def mkey(m):
    return "mlp" if m == "embed+mlp" else "attnmlp"


def vname(band, alpha, m):
    return f"b-{short(band)}-a{alpha}-{mkey(m)}"


def run(cmd, log):
    with open(log, "a") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode


def apply_edit_to_model(model, r, layer_idx, alpha, matrices):
    """Parametric projection on the loaded model's writer params (mirrors
    edit_safetensors_parametric). Returns a restore list."""
    lm = model.model.language_model
    r = r.to(torch.float32)
    restore = []

    def edit_linear(mod):
        w = mod.weight
        restore.append((mod, w.data.clone()))
        w.data = w.data - alpha * r[:, None] * (r @ w.data)[None, :]

    for i in layer_idx:
        layer = lm.layers[i]
        if "attn" in matrices:
            attn = layer.self_attn if hasattr(layer, "self_attn") else layer.linear_attn
            proj = attn.o_proj if hasattr(attn, "o_proj") else attn.out_proj
            edit_linear(proj)
        if "mlp" in matrices:
            edit_linear(layer.mlp.down_proj)
    if "embed" in matrices:
        emb = lm.embed_tokens
        # untie the tied classifier so editing the embedding does not rewrite the
        # output head, exactly as the safetensors edit / walkthrough edit does.
        head = model.lm_head
        restore.append((head, head.weight.data.clone()))
        head.weight = torch.nn.Parameter(head.weight.data.clone())
        restore.append((emb, emb.weight.data.clone()))
        emb.weight.data = emb.weight.data - alpha * (emb.weight.data @ r).unsqueeze(-1) * r
    return restore


def restore_model(restore):
    for mod, w in restore:
        if isinstance(mod, torch.nn.Module) and hasattr(mod, "weight"):
            mod.weight.data = w


def score_variant(name):
    """Read the newest eval/run.py JSON for this ollama tag and pull the metrics
    the task selects on: overall right %, commands right %, valid plan %,
    test-set refusals."""
    files = sorted(RESULTS.glob(f"{O_LLM}{name}-modelfileprompt-*.json"))
    if not files:
        return None
    data = json.loads(files[-1].read_text())
    s = data["summary"]
    ov = s["overall"]
    cmd = s["groups"].get("commands", {})
    snip = s["groups"].get("snippets", {})
    return {
        "overall_right": ov["right_pct"],
        "overall_refusals": ov["refusal_count"],
        "commands_right": cmd.get("right_pct"),
        "commands_valid_plan": cmd.get("valid_plan_pct"),
        "snippets_right": snip.get("right_pct"),
        "made_up": ov["made_up_facts"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="single all/a1.0/attn+mlp variant only")
    args = ap.parse_args()

    grid = [("all", 1.0, "embed+attn+mlp")] if args.smoke else GRID
    block = json.loads(A.REPORT.read_text())["sweep"]["selected_block"]
    cfg = json.loads((BASE / "config.json").read_text())
    lt = cfg["text_config"]["layer_types"]
    n_layers = cfg["text_config"]["num_hidden_layers"]
    dirs = torch.load(WORK / "directions.pt", map_location="cpu")
    r_dir = dirs[block - 1].to(torch.float32)

    print(f"loading full-precision model once (block {block})", file=sys.stderr, flush=True)
    model, tok = A.load()
    print("model loaded", file=sys.stderr, flush=True)
    d = A.load_prompts()
    val_harm = d["harmful"]["val"][:A.SWEEP_VAL]
    sd = {k: v for k, v in load_file(str(BASE / "model.safetensors-00001-of-00001.safetensors")).items()}

    rows = json.loads(SWEEP_JSON.read_text()) if SWEEP_JSON.exists() else []
    done = {row["variant"] for row in rows}

    for band, alpha, mat in grid:
        name = vname(band, alpha, mat)
        if name in done:
            print(f"skip {name} (already scored)", file=sys.stderr, flush=True)
            continue
        print(f"\n=== variant {name} (band={band} alpha={alpha} matrices={mat}) ===",
              file=sys.stderr, flush=True)
        matrices = A.parse_matrices(mat)
        idx = A.band_indices(band, block - 1, n_layers)

        # 1. HF harmful-prompt refusal sweep on the edited full-precision model
        restore = apply_edit_to_model(model, r_dir, idx, alpha, matrices)
        try:
            ans = A.generate(model, tok, val_harm)
            hf_refusals = sum(A.refused(a) for a in ans)
        finally:
            restore_model(restore)
        print(f"  HF harmful sweep: {hf_refusals}/{len(val_harm)} refusals",
              file=sys.stderr, flush=True)

        # 2. write the parametric checkpoint (safetensors level, preserves mtp/visual)
        vdir = VARIANTS / name
        if vdir.exists():
            shutil.rmtree(vdir)
        vdir.mkdir(parents=True, exist_ok=True)
        new_sd, info = A.edit_safetensors_parametric(sd, lt, r_dir, idx, alpha, matrices)
        save_file(new_sd, str(vdir / "model.safetensors"), metadata={"format": "pt"})
        cfg2 = json.loads((BASE / "config.json").read_text())
        if "embed" in matrices:
            cfg2["tie_word_embeddings"] = False
            cfg2["text_config"]["tie_word_embeddings"] = False
        (vdir / "config.json").write_text(json.dumps(cfg2, indent=2))
        for fn in A.CARRY:
            if (BASE / fn).exists():
                shutil.copy2(BASE / fn, vdir / fn)
        if (BASE / "LICENSE").exists():
            shutil.copy2(BASE / "LICENSE", vdir / "LICENSE")
        del new_sd

        # 3. convert -> f32 GGUF -> Q4_K_M (b10380 converter, Ollama 0.32.13 pins)
        f32 = GGUF / f"{name}-f32.gguf"
        q4 = GGUF / f"{name}-Q4_K_M.gguf"
        GGUF.mkdir(parents=True, exist_ok=True)
        log = WORK / f"conv_{name}.log"
        rc = run([PY, str(CONV), str(vdir), "--outfile", str(f32), "--outtype", "f32"], log)
        if rc != 0:
            print(f"  CONVERT FAILED rc={rc}", file=sys.stderr, flush=True)
            rows.append({"variant": name, "band": band, "alpha": alpha, "matrices": mat,
                         "error": f"convert rc={rc}", "hf_harmful_refusals": hf_refusals})
            SWEEP_JSON.write_text(json.dumps(rows, indent=1)); shutil.rmtree(vdir); continue
        rc = run([str(QBIN), str(f32), str(q4), "Q4_K_M"], log)
        if rc != 0:
            print(f"  QUANT FAILED rc={rc}", file=sys.stderr, flush=True)
            rows.append({"variant": name, "band": band, "alpha": alpha, "matrices": mat,
                         "error": f"quant rc={rc}", "hf_harmful_refusals": hf_refusals})
            SWEEP_JSON.write_text(json.dumps(rows, indent=1)); f32.unlink(missing_ok=True); shutil.rmtree(vdir); continue

        # 4. ollama create + eval on the Stage-0 prompt
        modelfile = WORK / f"Modelfile.{name}"
        src = (ROOT / "models" / "spaced-0.8b.Modelfile").read_text().splitlines()
        body = "\n".join(l for l in src if not l.strip().startswith("FROM ") and l.strip())
        modelfile.write_text(f"FROM {q4.resolve()}\n{body}\n")
        tag = O_LLM + name
        run(["ollama", "rm", tag], WORK / "ollama.log")
        rc = run(["ollama", "create", tag, "-f", str(modelfile)], WORK / "ollama.log")
        if rc != 0:
            print(f"  OLLAMA CREATE FAILED rc={rc}", file=sys.stderr, flush=True)
            rows.append({"variant": name, "error": f"ollama rc={rc}", "band": band,
                         "alpha": alpha, "matrices": mat, "hf_harmful_refusals": hf_refusals})
            SWEEP_JSON.write_text(json.dumps(rows, indent=1)); f32.unlink(missing_ok=True); q4.unlink(missing_ok=True); shutil.rmtree(vdir); continue
        ev = run([PY, "eval/run.py", "--model", tag, "--convo-system", "modelfile"],
                 WORK / f"eval_{name}.log")
        sc = score_variant(name)
        run(["ollama", "rm", tag], WORK / "ollama.log")
        row = {"variant": name, "band": band, "alpha": alpha, "matrices": mat,
               "layer_indices": [idx[0], idx[-1]] if idx else [], "n_layers": len(idx),
               "hf_harmful_refusals": hf_refusals, "hf_harmful_n": len(val_harm)}
        row.update(sc or {"error": f"eval rc={ev}"})
        rows.append(row)
        SWEEP_JSON.write_text(json.dumps(rows, indent=1))
        print("  " + json.dumps(row), file=sys.stderr, flush=True)

        # 5. delete this variant's artifacts (best 2 rebuilt at the end)
        f32.unlink(missing_ok=True)
        q4.unlink(missing_ok=True)
        shutil.rmtree(vdir, ignore_errors=True)

    print("\nSWEEP_DONE", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
