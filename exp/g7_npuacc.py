import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, numpy as np; sys.path.insert(0, "src"); from runtime import Engine
e = Engine("models/i4cw", draft=False); z = np.load("cache/trace.npz"); ids, ref = z["ids"].tolist(), z["logits"]; ls = lambda x: x - np.logaddexp.reduce(x.astype(np.float64)); cap = lambda x: np.tanh(x.astype(np.float64) / 30) * 30; K, A, S = [], [], []
for i in range(0, 248, 8):
    y = e.check(ids[i:i + 8]); e.commit(8)
    for j in range(8): q, p = ls(cap(y[j])), ls(ref[i + j]); K.append((np.exp(p) * (p - q)).sum()); A.append(q.argmax() == p.argmax()); S.append(-q[ids[i + j + 1]])
print(f"NPU version, batches of 8: {len(K)} tokens, KL mean {np.mean(K):.5f} median {np.median(K):.5f} max {max(K):.3f}, top1 {np.mean(A):.4f}, NLL {np.mean(S[:-1]):.4f}   reference NLL {np.mean([-ls(ref[i])[ids[i + 1]] for i in range(247)]):.4f}")
