import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path.insert(0, "src"); from runtime import Engine
e = Engine("models/i4cw", draft=False); ids = np.load("cache/trace.npz")["ids"].tolist(); e.forward(ids[:40]); [e.forward([t]) for t in ids[40:44]]; M = {"": "new", "ph": "no preparation, old gates", "pha": "same, blocking calls", "p": "new gates, no preparation"}; R = {m: [] for m in M}
for i in range(26):
    for m in (list(M) if i % 2 else list(M)[::-1]): e.ab = m; e.time = {k: 0 for k in e.time}; n = e.n; t = time.perf_counter(); e.run([ids[44 + i]]); R[m].append([time.perf_counter() - t] + [e.time[k] for k in ("attn", "experts", "host")])
for m, r in R.items(): r = np.median(np.array(r)[2:], 0) * 1e3; print(f"{M[m]:28} total {r[0]:.0f} ms  attention {r[1]:.0f}  experts {r[2]:.0f}  host {r[3]:.0f}")
