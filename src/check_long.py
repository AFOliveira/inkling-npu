"""Cache windows (511 -> 1,023 -> large) and ring wrap-around against a 1,400-token CPU reference; batches that cross a switch against single tokens."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path.insert(0, "src"); from runtime import Engine
z = np.load("cache/long.npz"); ids, pos, ref = z["ids"].tolist(), z["pos"].tolist(), z["logits"]; e = Engine("models/i4cw"); ls = lambda x: x - np.logaddexp.reduce(x.astype(np.float64)); cap = lambda x: np.tanh(x.astype(np.float64) / 30) * 30; t = time.time(); kl = lambda r, q: (np.exp(r) * (r - q)).sum()
def upto(n):
    while e.n < n: k = min(128, n - e.n); e.forward(ids[e.n:e.n + k], False)
for edge in (511, 1023):
    upto(edge - 5); out = []
    y = [ls(cap(q)) for q in e.check(ids[edge - 5:edge + 3])]; e.commit(2); y2 = [ls(cap(q)) for q in e.check(ids[edge - 3:edge + 5])]; e.commit(8); a = ls(e.forward([ids[edge + 5]]))       # keep 2 of 8, redo, go on
    print(f"batches across {edge}: windows now {e.windows(e.n, 1)}, overlap of the two batches KL {np.mean([kl(p, q) for p, q in zip(y[2:], y2)]):.5f}, same top token {np.mean([p.argmax() == q.argmax() for p, q in zip(y[2:], y2)]):.2f}", flush=True)
for i, p in enumerate(pos):
    if p < e.n: continue
    upto(p); q, r = ls(e.forward([ids[p]])), ls(ref[i]); print(f"pos {p:4} windows {e.windows(e.n, 1)}  KL {kl(r, q):.5f}  top1 {'same' if q.argmax() == r.argmax() else 'DIFF'}", flush=True)
print(f"{len(ids)} tokens in {time.time()-t:.0f}s")
