# where a draft's time goes, in the real rhythm (after a check of 8 tokens)
import os, sys, time; os.environ["OPENBLAS_NUM_THREADS"] = "1"; sys.path[:0] = ["src", "exp"]; import numpy as np, runtime as R; from gpu import GpuEngine; from tokenizers import Tokenizer
e = GpuEngine("models/i4cw", 1024, verbose=False); q = Tokenizer.from_file("models/src/tokenizer.json").encode(open("cache/long.txt").read()[:4000]).ids; pc = time.perf_counter; D = e.draft; T = {}
def wrap(o, n, k):
    f = getattr(o, n)
    def g(*a, **b): t = pc(); r = f(*a, **b); T.setdefault(k, []).append((pc() - t) * 1e3); return r
    try: setattr(o, n, g)
    except AttributeError: pass
class Req:
    def __init__(s, r, k): s.r, s.k = r, k
    def infer(s): t = pc(); s.r.infer(); T.setdefault(s.k, []).append((pc() - t) * 1e3)
    def __getattr__(s, n): return getattr(s.r, n)
D.req = {C: (Req(r, "npu guess" if C == 0 else f"npu context {C}"), b) for C, (r, b) in D.req.items()}; wrap(e, "output", "output layer"); wrap(D, "join", "wait for context"); wrap(D, "rope", "rope"); wrap(D, "context", "context all")
e.prefill(q[:64]); i = 64
while i + 9 < 700: t = pc(); D.guess(q[i], lambda a, v: (int(a[0]), None), lambda c: False); T.setdefault("guess all", []).append((pc() - t) * 1e3); t = pc(); e.check(q[i:i + 8]); T.setdefault("check all", []).append((pc() - t) * 1e3); t = pc(); e.commit(8); T.setdefault("commit", []).append((pc() - t) * 1e3); i += 8
print("  ".join(f"{k} {np.median(v):.2f} ms (x{len(v)})" for k, v in T.items()), flush=True); os._exit(0)
