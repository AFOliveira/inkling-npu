"""Batches of up to 8 tokens with late commit and roll-back, against the CPU reference; then the NPU draft against the same draft in PyTorch (cache/gen*.npz)."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path.insert(0, "src"); from runtime import NV; from gpu import open_engine
z = np.load("cache/trace.npz"); ids, ref = z["ids"].tolist(), z["logits"]; e = open_engine("models/i4cw", gpu="NPU_ONLY" not in os.environ); print(type(e).__name__, f"{int(open('/proc/self/statm').read().split()[1]) * 4096 / 2**30:.1f} GiB resident")
ls = lambda x: x - np.logaddexp.reduce(x.astype(np.float64)); cap = lambda x: np.tanh(x.astype(np.float64) / 30) * 30; rng = np.random.default_rng(1); e.forward(ids[:40]); K, A, tm = [], [], {}
while e.n < 170:
    n = int(rng.integers(2, 9)); k = int(rng.integers(1, n + 1)); junk = ids[e.n:e.n + k] + rng.integers(0, NV, n - k).tolist(); t = time.perf_counter(); y = e.check(junk); tm.setdefault(n, []).append(time.perf_counter() - t)     # tokens after the first k are wrong and must leave no trace
    for i in range(k): q, r = ls(cap(y[i])), ls(ref[e.n + i]); K.append((np.exp(r) * (r - q)).sum()); A.append(q.argmax() == r.argmax())
    e.commit(k)
print(f"{len(K)} tokens in batches with roll-back: KL mean {np.mean(K):.4f} max {np.max(K):.3f} top1 agree {np.mean(A):.3f}"); print("ms per batch of n tokens (n - k of them random):", {n: round(np.median(t) * 1e3) for n, t in sorted(tm.items())}, {k: round(v) if k in ("steps",) else round(v, 2) for k, v in e.time.items()})
e.reset(); e.draft.reset(); r, G = [], []; gpu = hasattr(e, "start")          # the GPU draft reads the main model's states where they are: run the text; the NPU draft gets the reference's states
for k in ("code", "chat"):
    z = np.load("cache/gen.npz"); ids, n0, feat = z[k + "_ids"].tolist(), int(z[k + "_np"]), z[k + "_feat"].astype(np.float32); d = e.draft; e.reset(); d.reset(); L, t = [], []; e.prefill(ids[:n0]) if gpu else d.add(feat[:n0], 0)
    for p in range(n0, len(ids) - 8):
        t0 = time.perf_counter(); out, c = d.guess(ids[p], lambda i, v: (int(i[0]), None), lambda c: False); t.append(time.perf_counter() - t0); ok = [a == b for (a, _), b in zip(out, ids[p + 1:p + 8])]; L.append(ok.index(False) if False in ok else 7); e.forward(ids[p:p + 1], False) if gpu else d.add(feat[p:p + 1], p)
    r.append(f"{k} {np.mean(L[::4]):.2f} (every place: {np.mean(L):.2f})"); G.append(np.mean(L[::4]))
print("right guesses per block (PyTorch reference: code 3.82, chat 1.65):", ", ".join(r), f" {np.median(t)*1e3:.1f} ms per block")
sys.exit(int(np.mean(K) > .03 or G[0] < 3.2 or G[1] < 1.3))
