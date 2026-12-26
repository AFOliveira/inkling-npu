# whole gain: VERSION:points against each other in random order (points src = as g_submit does now). args: "src:src;src:src;AB_best:1,8,40,240" tokens,.. [rounds]
import ctypes; rng = np.random.default_rng(); F = ctypes.CDLL("exp/pmu/out/liba_flush2.so"); S = [(v, np.array([1, 8] + list(range(24, 768, 48)) if s == "src" else [int(x) for x in s.split(",")], np.int32)[:16], v + ":" + s) for v, s in (x.split(":") for x in args[0].split(";"))]; R = int(args[2]) if len(args) > 2 else 30
def go(e, q, pts): F.fl_points(pts.ctypes.data_as(ctypes.c_void_p), len(pts)); h = e.start(q); F.fl_send(); e.finish(h, len(q))
try:
    assert F.fl_on2() == 0, "no slot"
    for v in dict.fromkeys(v for v, _, _ in S):
        e = load(v); e.reset()
        for i in range(0, 1500, 250): go(e, (ids * 40)[i:i + 250], S[0][1]); e.commit(250)
    for T in map(int, args[1].split(",")):
        q = (ids * 41)[1500:1500 + T]; W = [[] for _ in S]; n = R if T < 9 else max(8, R // 4)
        for r in range(n + 1):
            for k in rng.permutation(len(S)):
                t = pc(); go(load(S[k][0]), q, S[k][1]); t = pc() - t
                if r: W[k].append(t)
        W = np.array(W); X = W / W[0]; print(f"T={T}: " + "   ".join(f"[{s[2]}] {np.median(w)*1e3:.2f} ({(np.median(x)-1)*100:+.1f}% ±{1.25*(np.percentile(x, 75)-np.percentile(x, 25))/1.35/n**.5*100:.1f})" for s, w, x in zip(S, W, X)), flush=True)
finally: print("restored" if F.fl_off() == 0 else "NOT RESTORED")
