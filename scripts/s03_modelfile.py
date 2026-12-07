#!/usr/bin/env python3
"""Task s03: build the Modelfile for spaced:0.8b-db.

The release Modelfile (work/Modelfile.lora.fromhistory) with exactly three
changes, so training, inference and deployment agree:

  - FROM: the s03 GGUF (default work/spaced-0.8b-db-Q4_K_M.gguf)
  - SYSTEM: the release SYSTEM + DB_RULE (factbase.generate) - the exact prompt
    the db-query rows were trained with (scripts/gen_db_train_data.py)
  - PARAMETER num_gpu 0: Strata owns the GPU; measured 2026-12-07 that ollama
    0.32 honours it and serves the model 100% CPU.

Every other line (comments, temperature, num_predict, num_ctx) is copied
verbatim. Usage:

  python3 scripts/s03_modelfile.py                      # real model paths
  python3 scripts/s03_modelfile.py --gguf X --out Y    # smoke / tests
"""
from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from factbase.generate import DB_RULE  # noqa: E402

RELEASE = REPO / "work" / "Modelfile.lora.fromhistory"


def build(release_text: str, gguf: str) -> str:
    """Release Modelfile text -> s03 Modelfile text (pure, testable)."""
    out = []
    for ln in release_text.splitlines():
        if ln.startswith("FROM "):
            out.append(f"FROM {gguf}")
        elif ln.startswith('SYSTEM "'):
            body = ln[len('SYSTEM "'):-1]        # keep the release \n escaping
            out.append(f'SYSTEM "{body}\\n{DB_RULE}"')
        else:
            out.append(ln)
    out.append("# Strata owns the GPU; serve on CPU (measured 2026-12-07).")
    out.append("PARAMETER num_gpu 0")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=str(REPO / "work" / "spaced-0.8b-db-Q4_K_M.gguf"))
    ap.add_argument("--out", default=str(REPO / "work" / "Modelfile.db"))
    args = ap.parse_args()
    text = build(RELEASE.read_text(encoding="utf-8"), args.gguf)
    pathlib.Path(args.out).write_text(text, encoding="utf-8")
    sys_line = next(ln for ln in text.splitlines() if ln.startswith('SYSTEM "'))
    print(f"wrote {args.out}: FROM {args.gguf}; SYSTEM {len(sys_line)} chars "
          f"(release + DB_RULE); PARAMETER num_gpu 0")


if __name__ == "__main__":
    main()