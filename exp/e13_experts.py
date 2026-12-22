import sys; sys.path[:0] = ["src", "exp"]
exec(open("exp/e5_kv.py").read().split('def kv(P')[0].replace("range(80)", "range(60)")); import graphs as Q
i4 = ov.Type.i4
def ex(T, K, mode="mask"):
    g = G(); x = g.inp("x", (T, H)); tot = None
    for e in range(K):
        y = op.multiply(mm(Q.act(mm(x, g.w(f"U{e}", H, H, i4), False, True)), g.w(f"D{e}", H, I, i4), False, True), g.inp(f"g{e}", (T, 1))); tot = y if tot is None else op.add(tot, y)
    g.out("m", tot); return g.model("m")
for T, K in ((8, 8), (8, 16), (8, 4), (4, 8), (4, 16), (4, 4), (6, 8), (8, 12), (8, 24)): bench(f"T={T} K={K} experts ({K*3.98:.0f} MB)", ex(T, K))
def hd(T, t): g = G(); g.out("l", mm(g.inp("x", (T, H)), g.w("Wu", 200058, H, t), False, True)); return g.model("h")
bench("head T=1 i8", hd(1, ov.Type.i8)); bench("head T=4 i8", hd(4, ov.Type.i8)); bench("head T=8 i8", hd(8, ov.Type.i8)); bench("head T=8 i4", hd(8, i4))
