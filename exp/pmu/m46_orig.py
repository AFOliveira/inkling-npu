# the GPU engine against the ORIGINAL weights (cache/exact_logits.npy: official code, fp32), one token at a time
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"; import sys, time, numpy as np; sys.path[:0] = ["src"]; from gpu import open_engine
ids, ref = np.load("cache/trace.npz")["ids"].tolist(), np.load("cache/exact_logits.npy"); e = open_engine("models/i4cw", verbose=False); e.warm(); L, ts = [], []
for t in ids: a = time.perf_counter(); L.append(e.forward([t]).copy()); ts.append(time.perf_counter() - a)
ls = lambda x: x - np.logaddexp.reduce(x.astype(np.float64)); q, p = [ls(x) for x in L], [ls(x) for x in ref]; n = len(ids) - 1
print(f"{len(ids)} tokens vs original weights: top1 agree {np.mean([a.argmax()==b.argmax() for a,b in zip(q,p)]):.3f}, KL mean {np.mean([(np.exp(b)*(b-a)).sum() for a,b in zip(q,p)]):.4f}, NLL {np.mean([-q[i][ids[i+1]] for i in range(n)]):.3f} vs {np.mean([-p[i][ids[i+1]] for i in range(n)]):.3f}; one token at a time {1/np.median(ts):.1f} tok/s")
