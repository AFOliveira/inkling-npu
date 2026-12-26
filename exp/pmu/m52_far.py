# cost of a batch at far positions: an engine of its own with a large context. args: tokens,.. positions,..   (runs alone: stop the bench first)
import os, sys, time; os.environ["OPENBLAS_NUM_THREADS"] = "1"; sys.path[:0] = ["src", "exp"]; import numpy as np; from gpu import open_engine
bs, ps = (list(map(int, a.split(","))) for a in sys.argv[1:3]); mem = lambda: int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 1048576; a0 = mem(); t0 = time.time(); e = open_engine("models/i4cw", max(ps) + 512, verbose=False); L = e.L; r = np.random.default_rng(0); pc = time.perf_counter; q = (np.load("cache/trace.npz")["ids"].tolist() * 3)[:256]; print(f"start {time.time()-t0:.1f} s, {a0-mem():.1f} GB")
for K, V, cap, full in e.kv:
    for X, sc in ((K, .05), (V, .024)):
        b = r.integers(-127, 128, (4096, 2112), np.int8); b[:, 2048:] = np.full((4096, 16), sc, np.float32).view(np.int8); n = 8 * (cap // 16)
        for o in range(0, n, 4096): m = min(4096, n - o); L.g_copy(X + o * 2112, b.ctypes.data, m * 2112)
for T in bs:
    for p in ps:
        w, A = [], []
        for _ in range(3 if T > 8 else 6): e.reset(); e.n = p; t = pc(); e.run(q[:T]); w.append(pc() - t)
        e.prof = 1; e.reset(); e.n = p; e.run(q[:T]); e.prof = 0; sp = L.g_spans(); A = sum(sp[2 * c + 1] - sp[2 * c] for c in range(e.first, e.end) if sp[2 * c] and L.g_name(c).startswith(b"attn")) / 1e6
        e.head(0, 1); assert np.isfinite(e.LG[0, :1000]).all(); print(f"T={T:3d} at {p:6d}: {np.median(w)*1e3:7.1f} ms, attention {A:7.1f}   ({T/np.median(w):.0f} tok/s)", flush=True)
