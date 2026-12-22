import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path.insert(0, "src"); from gpu import GpuEngine
e = GpuEngine("models/i4cw"); z = np.load("cache/trace.npz"); ids = z["ids"].tolist(); pc = time.perf_counter; e.warm(); e.prefill(ids[:60]); R = {n: [] for n in range(1, 9)}; D = []; pick = lambda i, v: (int(i[0]), None)
for r in range(9):
    for n in R: a = pc(); y = e.check(ids[e.n:e.n + n]); R[n].append(pc() - a)
    e.commit(2); e.time["draft"] = e.time["chain"] = 0; a = pc(); e.draft.guess(ids[e.n], pick, lambda c: False); D.append((pc() - a, e.time["chain"]))
m = {n: np.median(t) * 1e3 for n, t in R.items()}; print("ms per batch of n, output layer included:", {n: round(v) for n, v in m.items()}, "relative:", {n: round(v / m[1], 2) for n, v in m.items()}); d = np.median(D, 0) * 1e3; print(f"draft: {d[0]:.1f} ms, of which linking 7 guesses on the CPU {d[1]:.1f} ms")
r, b = e.draft.req[0]; t = []; [(a := pc(), r.infer(), t.append(pc() - a)) for _ in range(8)]; q = e.draft.req[8][0]; u = []; [(a := pc(), q.infer(), u.append(pc() - a)) for _ in range(8)]; h = []; [(a := pc(), e.output(b["h"]), h.append(pc() - a)) for _ in range(8)]; print(f"draft body on the NPU {np.median(t)*1e3:.1f} ms, context {np.median(u)*1e3:.1f} ms, output layer on the GPU {np.median(h)*1e3:.1f} ms")
