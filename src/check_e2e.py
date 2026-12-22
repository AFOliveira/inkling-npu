import os
import sys, time, numpy as np; sys.path.insert(0, "src"); from gpu import open_engine
tr = np.load("cache/trace.npz"); ids, ref = tr["ids"], tr["logits"]; N = int(sys.argv[1]); mem = lambda: int(next(l for l in open("/proc/meminfo") if "MemAvailable" in l).split()[1]) / 1048576
m0 = mem(); e = open_engine("models/i4cw", gpu="NPU_ONLY" not in os.environ); print(f"RAM used by the engine: {m0-mem():.1f} GiB, still available {mem():.1f} GiB", flush=True)
ls = lambda x: x - np.logaddexp.reduce(x.astype(np.float64)); kl, ag, nll, nr = [], [], [], []; t = time.time()
for i in range(N):
    q, p = ls(e.forward([int(ids[i])])), ls(ref[i]); kl.append((np.exp(p) * (p - q)).sum()); ag.append(q.argmax() == p.argmax())
    if i + 1 < len(ids): nll.append(-q[ids[i + 1]]); nr.append(-p[ids[i + 1]])
dt = time.time() - t; T = e.time
print(f"{N} tokens: KL vs reference mean {np.mean(kl):.4f} median {np.median(kl):.4f} max {np.max(kl):.3f}  top1 agree {np.mean(ag):.3f}  NLL {np.mean(nll):.3f} (reference {np.mean(nr):.3f})  {N/dt:.2f} tok/s")
print("ms/token:", {k: round(v / T["steps"] * 1e3, 1) for k, v in T.items() if k != "steps"})
