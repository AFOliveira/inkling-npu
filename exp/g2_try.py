import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path.insert(0, "src"); from gpu import GpuEngine
e = GpuEngine("models/i4cw"); z = np.load("cache/trace.npz"); ids, ref = z["ids"].tolist(), z["logits"]; ls = lambda x: x - np.logaddexp.reduce(x.astype(np.float64)); kl = lambda q, p: (np.exp(p) * (p - q)).sum()
e.forward(ids[:1]); e.reset(); K, A, t = [], [], time.time()
for i in range(30): q, p = ls(e.forward([ids[i]])), ls(ref[i]); K.append(kl(q, p)); A.append(q.argmax() == p.argmax())
print(f"30 single tokens: KL mean {np.mean(K):.4f} max {np.max(K):.4f} top1 {np.mean(A):.2f}  {30/(time.time()-t):.1f} tok/s", {k: round(v / e.time['steps'] * 1e3, 1) for k, v in e.time.items() if k != "steps"})
