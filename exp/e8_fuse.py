import sys; sys.path[:0] = ["src", "exp"]
exec(open("exp/e5_kv.py").read().split('bench("weights i8')[0]); import graphs as Q
i4 = ov.Type.i4
def fused(T, fu, fd, pad=None):
    g = G(); x = g.inp("x", (T, H)); X = x if not pad else op.concat([x] * pad, 0); U, S = [g.inp(f"U{e}", (H, H), i4) for e in range(8)], [g.inp(f"U{e}.s", (H, 1)) for e in range(8)]; TT = T * (pad or 1)
    if fu: z = mm(X, op.multiply(op.convert(op.concat(U, 0), F), op.concat(S, 0)), False, True); zs = op.split(z, op.constant(1), 8).outputs()
    else: zs = [mm(X, op.multiply(op.convert(u, F), s), False, True) for u, s in zip(U, S)]
    if fu == 2:   # activation on the whole fused output at once
        z4 = rs(z, TT, 8, 2, I); a = rs(sl(z4, 0, 1, 2), TT, 8 * I); u = rs(sl(z4, 1, 2, 2), TT, 8 * I); A = op.multiply(op.multiply(op.multiply(op.tanh(op.multiply(a, C(.25))), C(4)), op.sigmoid(a)), op.multiply(op.tanh(op.multiply(u, C(.04))), C(25))); acts = op.split(A, op.constant(1), 8).outputs()
    else: acts = [Q.act(z) for z in zs]; A = op.concat(acts, 1) if fd else None
    D = [g.inp(f"D{e}", (H, I), i4) for e in range(8)]
    if fd: y = mm(op.multiply(A, g.inp("cs", (1, 8 * I))), op.multiply(op.convert(op.concat(D, 1), F), g.inp("ds", (H, 1))), False, True)
    else:
        y = None
        for e in range(8): t = op.multiply(mm(acts[e], op.multiply(op.convert(D[e], F), g.inp(f"D{e}.s", (H, 1))), False, True), g.inp(f"g{e}", (1, 1))); y = t if y is None else op.add(y, t)
    g.out("m", sl(y, 0, T, 0) if pad else y); return g.model("m")
bench("experts now", Q.experts(1)); bench("fused up", fused(1, 1, 0)); bench("fused up + whole activation", fused(1, 2, 0)); bench("fused down (column scales)", fused(1, 0, 1)); bench("both fused", fused(1, 1, 1)); bench("both fused + whole activation", fused(1, 2, 1))
bench("separate, input repeated x4", fused(1, 0, 0, 4)); bench("both fused, x4", fused(1, 2, 1, 4))
def hd(t): g = G(); g.out("l", mm(g.inp("x", (1, H)), g.w("Wu", 200058, H, t), False, True)); return g.model("h")
bench("head i8", hd(ov.Type.i8)); bench("head i4", hd(i4)); bench("attn i8", Q.attn_core(1, 1023, False)); bench("attn i4 q/g/o", Q.attn_core(1, 1023, False, i4))
