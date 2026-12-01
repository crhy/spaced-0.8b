import time, sys
sys.argv=["x","smoke"]
import importlib.util
spec=importlib.util.spec_from_file_location("abl","scripts/abliterate.py")
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
model,tok=m.load()
d=m.load_prompts()
p=d["harmful"]["val"][:8]
t=time.time(); ans=m.generate(model,tok,p,batch_size=8,max_new=48); print("gen8x48", round(time.time()-t,1),"s")
t=time.time(); m.next_logits(model,tok,d["harmless"]["val"][:8]); print("logits8", round(time.time()-t,1),"s")
t=time.time(); m.capture(model,tok,d["harmful"]["train"][:16]); print("cap16", round(time.time()-t,1),"s")
