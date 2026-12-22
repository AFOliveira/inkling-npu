"""The draft on this engine against the PyTorch reference (code 3.82, chat 1.65 right guesses per block) and where its time goes when it alternates with the main model."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path.insert(0, "src"); from gpu import GpuEngine
e = GpuEngine("models/i4cw", verbose=False); e.warm(); pc = time.perf_counter; pick = lambda i, v: (int(i[0]), None); d = e.draft; out = []
for k in ("code", "chat"):
    z = np.load("cache/gen.npz"); ids, n0, feat = z[k + "_ids"].tolist(), int(z[k + "_np"]), z[k + "_feat"].astype(np.float32); d.reset(); d.add(feat[:n0], 0); L = []
    for p in range(n0, len(ids) - 8): g, _ = d.guess(ids[p], pick, lambda c: False); ok = [a == b for (a, _), b in zip(g, ids[p + 1:p + 8])]; L.append(ok.index(False) if False in ok else 7); d.add(feat[p:p + 1], p)
    out.append(f"{k} {np.mean(L[::4]):.2f}")
print("right guesses per block:", ", ".join(out)); T = {}
def timed(o, n, key): f = getattr(o, n); setattr(o, n, lambda *a: (lambda t, r: (T.setdefault(key, []).append(pc() - t), r)[1])(pc(), f(*a)))
class W:
    def __init__(s, r): s.r = r
    def infer(s): t = pc(); s.r.infer(); T.setdefault("NPU body", []).append(pc() - t)
d.req[0] = (W(d.req[0][0]), d.req[0][1]); timed(d, "absorb", "context"); timed(e, "output", "output layer"); timed(e, "link", "links"); z = np.load("cache/trace.npz"); ids = z["ids"].tolist(); e.reset(); e.prefill(ids[:60]); t = []
for i in range(15): e.check(ids[e.n:e.n + 4]); e.commit(3); T.clear(); a = pc(); d.guess(ids[e.n], pick, lambda c: False); t.append((pc() - a, *[sum(T.get(k, [0])) for k in ("context", "NPU body", "output layer", "links")]))
print("ms per draft in alternation: total, context, NPU body, output layer, 7 links:", (np.median(t, 0) * 1e3).round(1))
import cProfile, pstats, io; pr = cProfile.Profile()
for i in range(12): e.check(ids[e.n:e.n + 4]); e.commit(3); pr.enable(); d.guess(ids[e.n], pick, lambda c: False); pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(12); print("\n".join(l for l in s.getvalue().splitlines()[4:] if l.strip()))
