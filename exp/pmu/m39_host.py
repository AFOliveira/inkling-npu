# where a single-token step spends its time outside the GPU
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"; import sys, time, ctypes; sys.path[:0] = ["src", "exp"]; import numpy as np, chat; from check_speed_prompts import P; from gpu import open_engine
c = chat.Chat(open_engine("models/i4cw", verbose=False), temp=0, guess=False); e = c.e; e.warm(); pc = time.perf_counter; T = {}
def wrap(o, n, k=None):
    f = getattr(o, n)
    def g(*a, **b):
        t = pc(); r = f(*a, **b); T.setdefault(k or n, []).append(pc() - t); return r
    setattr(o, n, g)
for n in ("start", "head", "finish", "commit", "forward"): wrap(e, n)
wrap(c, "dist"); wrap(c, "draw"); L = e.L
t = pc(); "".join(x for _, x in c.reply(P["pt"], 120)); n = c.stats["new"]; print(f"{c.stats['tok_s']:.1f} tok/s = {1e3/c.stats['tok_s']:.2f} ms a token")
for k, v in T.items(): print(f"  {k:8s} {np.median(v)*1e3:7.3f} ms x {len(v)/n:.2f}")
# the GPU's own time for the same steps, by its clock
W = []
for i in range(20): t = pc(); e.forward([1000 + i], raw=True); W.append(pc() - t)
print(f"  the same steps back to back: {np.median(W)*1e3:.2f} ms")
for i in range(6): time.sleep(.01); t = pc(); e.forward([1000 + i], raw=True); W.append(pc() - t)
print(f"  after 10 ms of rest: {np.median(W[-6:])*1e3:.2f} ms")
e.prof = 1; S = []
for i in range(10):
    e.forward([1000 + i], raw=True); sp = L.g_spans(); x = [(sp[2*k], sp[2*k+1]) for k in range(e.first, e.out + 6) if sp[2*k]]; m = max(b for a, b in x); x = [(a, b) for a, b in x if a > m - 1e8]; S.append((m - min(a for a, b in x)) / 1e6)
print(f"  GPU, first start to last end incl. output layer: {np.median(S):.2f} ms")
