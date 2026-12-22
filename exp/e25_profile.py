import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path.insert(0, "src"); import runtime as R; from runtime import Engine, LIB, ptr
e = Engine("models/i4cw"); z = np.load("cache/gen.npz"); ids = z["code_ids"].tolist(); pc = time.perf_counter; e.forward(ids[:41]); T = {}
def wrap(o, n, tag):
    f = getattr(o, n)
    def g(*a):
        t = pc(); r = f(*a); T.setdefault(tag, []).append(pc() - t); return r
    setattr(o, n, g)
def rep(n, k=8):
    e.time = {x: 0 for x in e.time}; T.clear(); t = pc(); c = 0
    for i in range(k): e.run(ids[41:41 + n]); c += 1
    w = (pc() - t) / k * 1e3; print(f"n={n}: {w:.0f} ms per batch", {x: round(v / k * 1e3, 1) for x, v in e.time.items() if v and x not in ("steps", "calls")}, {x: f"{sum(v)/k*1e3:.1f} ms in {len(v)//k} calls" for x, v in T.items()})
e.run(ids[41:49]); e.run(ids[41:45]); e.run(ids[41:42]); rep(1); rep(2); rep(4); rep(8)
wrap(e, "bind", "binding experts"); wrap(e, "experts_few", "experts_few"); wrap(e, "keep_kv", "keep_kv")
class L:                                                             # time the C helper calls
    def __getattr__(s, n):
        f = getattr(LIB, n)
        def g(*a): t = pc(); r = f(*a); T.setdefault(n, []).append(pc() - t); return r
        return g
R.LIB = L(); rep(8); D = e.stage[8]["v"]; x = [D[v]["reqs"][511] for v in range(48)]; t = pc(); [r.infer() for r in x]; print(f"48 attention calls alone {(pc()-t)*1e3:.0f} ms")
for K in (12, 16, 24): r = e.stage[8]["K"][K][0][0]; r.infer(); t = pc(); [r.infer() for _ in range(48)]; print(f"48 expert calls K={K} alone {(pc()-t)*1e3:.0f} ms", end="; ")
r = e.stage[8]["K"][16]; [q[0].infer() for q in r]; t = pc()
for _ in range(48): r[0][0].start_async(); r[1][0].start_async(); r[0][0].wait(); r[1][0].wait()
print(f"48 x two K=16 calls in flight {(pc()-t)*1e3:.0f} ms")
