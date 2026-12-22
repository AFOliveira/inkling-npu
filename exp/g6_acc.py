"""Accuracy over many tokens against the CPU reference, single tokens and batches of 8."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, numpy as np; sys.path.insert(0, "src"); from gpu import GpuEngine
e = GpuEngine("models/i4cw", opts=" ".join(sys.argv[2:]), draft=False); z = np.load("cache/trace.npz"); ids, ref = z["ids"].tolist(), z["logits"]; ls = lambda x: x - np.logaddexp.reduce(x.astype(np.float64)); cap = lambda x: np.tanh(x.astype(np.float64) / 30) * 30; N = int(sys.argv[1])
for B in (1, 8):
    e.reset(); K, A, S = [], [], []
    for i in range(0, N, B):
        y = e.check(ids[i:i + B]); e.commit(len(y))
        for j in range(len(y)): q, p = ls(cap(y[j])), ls(ref[i + j]); K.append((np.exp(p) * (p - q)).sum()); A.append(q.argmax() == p.argmax()); S.append(-q[ids[i + j + 1]] if i + j + 1 < len(ids) else 0)
    print(f"{' '.join(sys.argv[2:]) or 'default':12} batches of {B}: {len(K)} tokens, KL mean {np.mean(K):.5f} median {np.median(K):.5f} max {max(K):.3f}, top1 {np.mean(A):.4f}, NLL {np.mean(S[:-1]):.4f}", flush=True)
