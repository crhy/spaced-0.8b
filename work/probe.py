import torch, transformers, json
from transformers import AutoModel, AutoTokenizer, AutoProcessor
P = "work/base"
print("transformers", transformers.__version__, "torch", torch.__version__)
tok = AutoTokenizer.from_pretrained(P, local_files_only=True)
print("has chat_template:", bool(getattr(tok, "chat_template", None)))
try:
    from transformers import AutoModelForImageTextToText
    m = AutoModelForImageTextToText.from_pretrained(P, local_files_only=True, dtype=torch.float32)
except Exception as e:
    print("I2T load failed:", type(e).__name__, e)
    m = AutoModel.from_pretrained(P, local_files_only=True, dtype=torch.float32)
m.eval()
names = [n for n, _ in m.named_modules()]
def show(pat):
    print(f"--- {pat} ---")
    for n in names:
        if pat in n and n.count(".")<=5:
            print(" ", n)
show("embed_tokens")
show("o_proj")
show("linear_attn.out_proj")
show("mlp.down_proj")
show("lm_head")
show("language_model")
# layer list
lm = m.model.language_model if hasattr(m,"model") and hasattr(m.model,"language_model") else None
print("language_model attr:", lm is not None, type(m.model).__name__)
if lm is not None:
    print("layers:", len(lm.layers), "type layer0:", type(lm.layers[0]).__name__)
    print("has embed_tokens:", hasattr(lm,"embed_tokens"))
    l0=lm.layers[0]
    print("layer0 submodules:", [a for a,_ in l0.named_children()])
    print("layer0.linear_attn children:", [a for a,_ in l0.linear_attn.named_children()] if hasattr(l0,'linear_attn') else None)
    l3=lm.layers[3]
    print("layer3 children:", [a for a,_ in l3.named_children()])
    print("layer3.self_attn children:", [a for a,_ in l3.self_attn.named_children()] if hasattr(l3,'self_attn') else None)
print("embed weight tied to lm_head:", end=" ")
try:
    print(m.lm_head.weight.data_ptr()==m.get_input_embeddings().weight.data_ptr())
except Exception as e:
    print("err",e)
print("input embeddings:", type(m.get_input_embeddings()).__name__, tuple(m.get_input_embeddings().weight.shape))
print("TIE cfg:", m.config.tie_word_embeddings, m.config.text_config.tie_word_embeddings)
