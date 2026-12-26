# how often should the queue be sent off? flush points of g_submit: 0: after 1 kernel, 1: 8, 2: 24, 3: 72, 4: 120, .. +48. args: versions,.. tokens,.. [position] [rounds]
import ctypes; F = ctypes.CDLL("exp/pmu/out/liba_flush.so"); F.fl_mask.argtypes = [ctypes.c_uint64]; vs = args[0].split(","); p = int(args[2]) if len(args) > 2 else 1500; R = int(args[3]) if len(args) > 3 else 40
P = {"all": range(64), "0 1 2 3 6": (0, 1, 2, 3, 6), "0 1 3": (0, 1, 3), "0 1 4": (0, 1, 4), "0 2 6": (0, 2, 6), "0 3": (0, 3), "0": (0,)}
assert F.fl_on() == 0, "no slot"
try:
    for T in map(int, args[1].split(",")):
        q = (ids * 41)[p:p + T]
        for v in vs:
            e = load(v); e.reset(); e.prefill((ids * 40)[:p]); W = {k: [] for k in P}; n = R if T < 9 else 6
            for r in range(n):
                for k in (list(P) if r % 2 else list(P)[::-1]):
                    F.fl_mask(sum(1 << i for i in P[k])); F.fl_zero(); t = pc(); h = e.start(q); F.fl_send(); u = pc(); e.finish(h, T); W[k].append((pc() - t, u - t))
            b = np.array(W["all"])[:, 0]; print(f"{v} T={T} at {p}: " + "   ".join(f"[{k}] {np.median(np.array(w)[:, 0])*1e3:.2f} ms ({(np.median(np.array(w)[:, 0] / b) - 1)*100:+.1f}% ±{1.25*np.std(np.array(w)[:, 0] / b)/n**.5*100:.1f}, sent after {np.median(np.array(w)[:, 1])*1e3:.1f})" for k, w in W.items()), flush=True)
finally: print("restored" if F.fl_off() == 0 else "NOT RESTORED")
