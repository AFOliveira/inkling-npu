"""Ring-buffer wrap (1,023 tokens) and the switch of the global layers to the large window, against a 1,400-token CPU reference."""
import sys, time, numpy as np; sys.path.insert(0, "src"); from runtime import Engine
z = np.load("cache/long.npz"); ids, pos, ref = z["ids"].tolist(), z["pos"].tolist(), z["logits"]; e = Engine("models/i4cw"); ls = lambda x: x - np.logaddexp.reduce(x.astype(np.float64)); t = time.time(); t_dec = []
def upto(n):   # feed everything before position n in chunks, then position n alone
    while e.n < n: k = min(128, n - e.n); e.forward(ids[e.n:e.n + k], False)
    t0 = time.perf_counter(); r = e.forward([ids[n]]); t_dec.append(time.perf_counter() - t0); return r
for i, p in enumerate(pos): q, r = ls(upto(p)), ls(ref[i]); print(f"pos {p:4} window {e.big:4}  KL {(np.exp(r)*(r-q)).sum():.5f}  top1 {'same' if q.argmax()==r.argmax() else 'DIFF'}  decode {t_dec[-1]*1e3:.0f}ms", flush=True)
print(f"{len(ids)} tokens in {time.time()-t:.0f}s")
