import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys; sys.path[:0] = ["src", "exp"]
exec(open("exp/e5_kv.py").read().split('def kv(P')[0].replace("range(80)", "range(40)").replace("ts[15:]", "ts[10:]")); import graphs as Q
i4 = ov.Type.i4
def act2(a, u): return op.multiply(op.multiply(op.multiply(op.tanh(op.multiply(a, C(.25))), C(4)), op.sigmoid(a)), op.multiply(op.tanh(op.multiply(u, C(.04))), C(25)))
def form(T, K, f):
    g = G(); x = g.inp("x", (T, H)); tot = None; ys = []; X = rs(x, 1, T, H) if f == "3d" else x
    for e in range(K):
        if f in ("split", "split3"): z = act2(mm(X, g.w(f"A{e}", I, H, i4), False, True), mm(X, g.w(f"B{e}", I, H, i4), False, True))
        elif f == "outscale": z = Q.act(op.multiply(mm(X, op.convert(g.inp(f"U{e}", (H, H), i4), F), False, True), g.inp(f"us{e}", (1, H))))
        elif f == "3d": z = Q.act(mm(X, g.w(f"U{e}", H, H, i4), False, True), 2)
        else: z = Q.act(mm(X, g.w(f"U{e}", H, H, i4), False, True))
        if f == "gin": z = op.multiply(z, g.inp(f"g{e}", (T, 1)))
        if f == "split3": y = op.concat([mm(z, g.w(f"D{e}a", I, I, i4), False, True), mm(z, g.w(f"D{e}b", I, I, i4), False, True)], 1)
        elif f == "outscale": y = op.multiply(mm(z, op.convert(g.inp(f"D{e}", (H, I), i4), F), False, True), g.inp(f"ds{e}", (1, H)))
        else: y = mm(z, g.w(f"D{e}", H, I, i4), False, True)
        if f != "gin": y = op.multiply(y, g.inp(f"g{e}", (T, 1)))
        ys.append(y); tot = y if tot is None else op.add(tot, y)
    g.out("m", tot); return g.model("m")
bench("(warm-up)", form(8, 16, "base"))
for f in sys.argv[1:]:
    if f.startswith("opt"): bench(f"T=8 K=16 {f}", form(8, 16, "base"), {"NPU_COMPILATION_MODE_PARAMS": {"opt2": "optimization-level=2 performance-hint-override=latency", "optlat": "performance-hint-override=latency", "optl2": "optimization-level=2"}[f]})
    else: bench(f"T=8 K=16 {f}", form(8, 16, f)); 
