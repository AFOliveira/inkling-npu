"""Time per token relative to a fixed NPU call measured right before it, so that power and thermal swings cancel. Run from either version's folder."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path.insert(0, "src"); from runtime import Engine
e = Engine("models/i4cw", verbose=False); ids = np.load("cache/trace.npz")["ids"].tolist(); pc = time.perf_counter; e.forward(ids[:40]); p = e.stage[1]["v"][3]["x"]; [e.forward([t]) for t in ids[40:43]]; R = {}
def probe(): t = pc(); [p.infer() for _ in range(6)]; return (pc() - t) / 6 * 1e3
def go(name, f, k):
    for i in range(k): a = probe(); t = pc(); f(i); t = (pc() - t) * 1e3; R.setdefault(name, []).append((t, (a + probe()) / 2))
go("1 token", lambda i: e.forward([ids[43 + i]]), 30)
if hasattr(e, "check"):
    for n in (4, 8): e.check(ids[80:80 + n]); go(f"{n} tokens", lambda i: (e.check(ids[80 + i:80 + i + n]), e.commit(1)), 12)
print(" | ".join(f"{k}: {np.median([t for t, _ in r]):.0f} ms, {np.median([t / a for t, a in r]):.0f} yardsticks of {np.median([a for _, a in r]):.2f} ms" for k, r in R.items()))
