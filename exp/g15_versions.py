import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys; sys.path[:0] = ["src"]; import chat; sys.path.append("/home/afonso/inkling-npu/exp"); from check_speed_prompts import P
try: from gpu import open_engine
except ImportError: from runtime import Engine as open_engine
c = chat.Chat(open_engine("models/i4cw", verbose=False), temp=0); c.e.warm(); o = []
for k in sys.argv[2:]: c.reset(); "".join(x for _, x in c.reply(P[k], int(sys.argv[1]))); o.append(f"{k} {c.stats['tok_s']:.1f}")
print(", ".join(o), "tok/s")
