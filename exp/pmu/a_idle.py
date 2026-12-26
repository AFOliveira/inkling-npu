# where does the time of a step go with chosen flush points? args: versions,.. tokens points|src. ms: whole step, before the first kernel, kernels (union), gaps up to 5 us, longer gaps (count), after the last kernel
import ctypes; F = ctypes.CDLL("exp/pmu/out/liba_flush2.so"); T = int(args[1]); q = (ids * 41)[1500:1500 + T]; L = base.L
try:
    assert F.fl_on2() == 0
    for v in args[0].split(","):
        e = load(v); e.reset(); F.fl_points(np.array([1, 8, 200], np.int32).ctypes.data_as(ctypes.c_void_p), 3); [(e.finish(e.start((ids * 40)[i:i + 250]), 250), e.commit(250)) for i in range(0, 1500, 250)] if 0 else e.prefill((ids * 40)[:1500])
        for s in args[2].split(";"):
            pts = np.array([1, 8] + list(range(24, 768, 48)) if s == "src" else [int(x) for x in s.split(",")], np.int32)[:16]; R = []
            for r in range(24):
                e.prof = 1; F.fl_points(pts.ctypes.data_as(ctypes.c_void_p), len(pts)); t = pc(); h = e.start(q); F.fl_send(); e.finish(h, T); t = (pc() - t) * 1e3; e.prof = 0; sp = L.g_spans(); k = sorted((sp[2 * c], sp[2 * c + 1]) for c in range(e.first, e.end) if sp[2 * c]); end = k[0][0]; busy = small = big = nb = ns = 0
                for a, b in k:
                    g = a - end
                    if g > 5000: big += g; nb += 1
                    elif g > 0: small += g; ns += 1
                    busy += max(0, b - max(a, end)); end = max(end, b)
                R.append((t, busy / 1e6, small / 1e6, ns, big / 1e6, nb, t - (end - k[0][0]) / 1e6))
            m = np.median(R[4:], 0); print(f"{v} T={T} points {s}: step {m[0]:.2f} ms with profiling; kernels {m[1]:.2f}; {m[3]:.0f} short gaps {m[2]:.2f}; {m[5]:.0f} long gaps {m[4]:.2f}; before and after {m[6]:.2f}", flush=True)
finally: print("restored" if F.fl_off() == 0 else "NOT RESTORED")
