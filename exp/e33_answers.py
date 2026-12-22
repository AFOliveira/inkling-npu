import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path[:0] = ["src"]; import chat; from runtime import Engine; sys.path.append("/home/afonso/inkling-npu/exp"); from check_speed_prompts import P
c = chat.Chat(Engine("models/i4cw", verbose=False), temp=0)
if hasattr(c.e, "warm"): c.e.warm()
else: c.e.forward([1]); c.e.reset()
o = []
for k in sys.argv[2:]: c.reset(); "".join(x for _, x in c.reply(P[k], int(sys.argv[1]))); o.append(f"{k} {c.stats['tok_s']:.2f}")
print(" tok/s, ".join(o) + " tok/s")
