# versions in random order (fixed turns favoured the one in the middle by 1-3%) with chosen flush points. args: versions,.. (at most 3) tokens,.. points|src [position] [rounds]. ± from the middle half, so that one interrupted step does not count
import ctypes; rng = np.random.default_rng(); F = ctypes.CDLL("exp/pmu/out/liba_flush2.so"); vs = args[0].split(","); assert len(vs) < 4; own = args[2] == "src"; pts = np.array([1, 8] + list(range(24, 768, 48)) if own else [int(x) for x in args[2].split(",")], np.int32)[:16]; p = int(args[3]) if len(args) > 3 else 1500; R = int(args[4]) if len(args) > 4 else 40
def go(e, q): F.fl_points(pts.ctypes.data_as(ctypes.c_void_p), len(pts)); h = e.start(q); F.fl_send(); e.finish(h, len(q))
try:
    assert F.fl_on2() == 0, "no slot"; E = [load(v) for v in vs]
    for e in E:
        e.reset()
        for i in range(0, p, 250): q = (ids * 40)[i:min(i + 250, p)]; go(e, q); e.commit(len(q))
    for T in map(int, args[1].split(",")):
        q = (ids * 41)[p:p + T]; W = [[] for _ in vs]; n = R if T < 9 else max(6, R // 6)
        for r in range(n + 1):
            for k in rng.permutation(len(vs)):
                t = pc(); go(E[k], q); t = pc() - t
                if r: W[k].append(t)
        W = np.array(W); X = W / W[0]; print(f"T={T} at {p}, points {args[2]}: " + "   ".join(f"{v} {np.median(w)*1e3:.2f} ({(np.median(x)-1)*100:+.1f}% ±{1.25*(np.percentile(x, 75)-np.percentile(x, 25))/1.35/n**.5*100:.1f})" for v, w, x in zip(vs, W, X)), flush=True)
finally: print("restored" if F.fl_off() == 0 else "NOT RESTORED")
