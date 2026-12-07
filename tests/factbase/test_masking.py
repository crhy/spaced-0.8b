"""Task s03: value masking in scripts/train_lora.py (LMLM: values stay out of the loss)."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent


def _tl():
    spec = importlib.util.spec_from_file_location(
        "tl", ROOT / "scripts" / "train_lora.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_tok(torch):
    """Per-character tokenizer shaped like the real one: 2-D input_ids and a
    nested offset_mapping (the shape that caused the tolist() bug)."""

    class FakeTok:
        def apply_chat_template(self, msgs, tokenize=False,
                                add_generation_prompt=False):
            out = "".join(f"{m['role']}: {m['content']}\n" for m in msgs)
            return out + ("assistant: " if add_generation_prompt else "")

        def __call__(self, text, **kw):
            ids = list(range(len(text)))
            offs = [[(i, i + 1) for i in range(len(text))]]
            return {"input_ids": torch.tensor([ids]),
                    "offset_mapping": torch.tensor(offs)}

    return FakeTok()


def test_mask_offsets():
    tl = _tl()
    offsets = [(0, 1), (2, 5), (6, 8)]
    assert tl.mask_offsets(offsets, (3, 4)) == [1]
    assert tl.mask_offsets(offsets, (0, 1)) == [0]
    assert tl.mask_offsets(offsets, (4, 7)) == [1, 2]
    assert tl.mask_offsets(offsets, (9, 10)) == []


def test_value_char_span():
    tl = _tl()
    row = {"gold": "prefix <s> value tail", "value": "value", "value_span": [11, 16]}
    assert tl.value_char_span(row) == (11, 16)
    bad = {"gold": "prefix <s> value tail", "value": "value", "value_span": [0, 2]}
    assert tl.value_char_span(bad) == (11, 16)          # falls back to find
    assert tl.value_char_span({"gold": "no value here"}) is None
    assert tl.value_char_span({"gold": "x", "value": "absent"}) is None


def test_encode_masks_value_tokens():
    torch = pytest.importorskip("torch")
    tl = _tl()
    gold, vspan = "<|db_retrieve|>ada lovelace|born_in<|/db|> London.", [43, 49]
    row = {"group": "general", "system": "SYS", "prompt": "Q", "snippets": [],
           "gold": gold, "value": "London", "value_span": vspan}
    tok = _fake_tok(torch)
    out = tl.encode(tok, row, max_length=200)
    assert out is not None
    ids, labels = out["ids"], out["labels"]
    prompt_txt = tok.apply_chat_template(
        [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Q"}],
        add_generation_prompt=True)
    p_len = len(prompt_txt)
    # the value's character range is fully masked out of the loss
    for i in range(p_len + vspan[0], p_len + vspan[1]):
        assert labels[i].item() == -100
    # the query span just before it stays supervised
    assert labels[p_len + 42].item() != -100
    # and the prompt is never supervised
    assert all(labels[i].item() == -100 for i in range(p_len))


def test_encode_drops_unlocatable_value():
    torch = pytest.importorskip("torch")
    tl = _tl()
    row = {"group": "general", "system": "SYS", "prompt": "Q", "snippets": [],
           "gold": "no value here", "value": "London"}
    assert tl.encode(_fake_tok(torch), row, max_length=200) is None