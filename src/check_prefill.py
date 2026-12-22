import sys, time, numpy as np; sys.path.insert(0, "src"); from gpu import open_engine
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
tr = np.load("cache/trace.npz"); ids, ref = tr["ids"].tolist(), tr["logits"]; e = open_engine("models/i4cw", gpu="NPU_ONLY" not in os.environ); ls = lambda x: x - np.logaddexp.reduce(x.astype(np.float64))
def cmp(name, lg, i): q, p = ls(lg), ls(ref[i]); print(f"{name:34} pos {i:3} KL {(np.exp(p)*(p-q)).sum():.5f} top1 {'same' if q.argmax()==p.argmax() else 'DIFF'}", flush=True)
for n in (128, 90, 13):
    e.reset(); e.time.update({k: 0 for k in e.time}); t = time.time(); lg = e.prefill(ids[:n]); dt = time.time() - t; cmp(f"prompt of {n} ({n/dt:.0f} tok/s)", lg, n - 1)
    for i in range(n, n + 3): cmp("   then decode", e.forward([ids[i]]), i)
e.reset(); t = time.time(); lg = e.prefill(ids[:249]); cmp(f"128+121 prefill ({249/(time.time()-t):.0f} tok/s)", lg, 248); cmp("   then decode", e.forward([ids[249]]), 249)
