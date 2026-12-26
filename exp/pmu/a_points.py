# after which kernels should a submission be sent off? args: tokens,.. "points;points;.." [position] [rounds] [version]; the first set is what the others are compared with. src: 1,8,24,72,120,..
import ctypes; rng = np.random.default_rng(); F = ctypes.CDLL("exp/pmu/out/liba_flush2.so"); p = int(args[2]) if len(args) > 2 else 1500; R = int(args[3]) if len(args) > 3 else 24; src = [1, 8] + list(range(24, 1000, 48)); e = load(args[4] if len(args) > 4 else "src")
S = {"as now": src[:16], "control": src[:16], **{x: [int(i) for i in x.split(",")] for x in args[1].split(";")}}
try:
    assert F.fl_on2() == 0, "no slot"
    for T in map(int, args[0].split(",")):
        q = (ids * 41)[p:p + T]; F.fl_points(np.array([1, 8, 200], np.int32).ctypes.data_as(ctypes.c_void_p), 3); e.reset(); W = {k: [] for k in S}; n = R if T < 9 else max(4, R // 6)
        for i in range(0, p, 250): F.fl_points(np.array([1, 8, 200], np.int32).ctypes.data_as(ctypes.c_void_p), 3); h = e.start((ids * 40)[i:min(i + 250, p)]); F.fl_send(); e.finish(h, min(250, p - i)); e.commit(min(250, p - i))
        for r in range(n + 1):
            for k in rng.permutation(list(S)):
                a = np.array(S[k], np.int32); F.fl_points(a.ctypes.data_as(ctypes.c_void_p), len(a)); t = pc(); h = e.start(q); F.fl_send(); e.finish(h, T)
                if r: W[k].append(pc() - t)
        b = np.array(W["as now"]); print(f"T={T} at {p}: " + "   ".join(f"[{k}] {np.median(w)*1e3:.2f} ({(np.median(np.array(w) / b) - 1)*100:+.1f}% ±{1.25*(np.percentile(np.array(w) / b, 75) - np.percentile(np.array(w) / b, 25))/1.35/n**.5*100:.1f})" for k, w in W.items()), flush=True)
finally: print("restored" if F.fl_off() == 0 else "NOT RESTORED")
