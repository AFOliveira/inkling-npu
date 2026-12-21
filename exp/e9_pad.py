import sys; sys.path[:0] = ["src", "exp"]
exec(open("exp/e8_fuse.py").read().split('bench("experts now"')[0])
def ex(p): 
    g = G(); x = g.inp("x", (1, H)); X = op.concat([x] * p, 0) if p > 1 else x; y = None
    for e in range(8): t = op.multiply(mm(Q.act(mm(X, g.w(f"U{e}", H, H, i4), False, True)), g.w(f"D{e}", H, I, i4), False, True), g.inp(f"g{e}", (1, 1))); y = t if y is None else op.add(y, t)
    g.out("m", sl(y, 0, 1, 0) if p > 1 else y); return g.model("m")
def wt(p, t=ov.Type.i8):
    g = G(); x = g.inp("x", (1, H)); R_ = lambda a: op.concat([a] * p, 0) if p > 1 else a; X = R_(x); outs = [sl(mm(X, g.w(n, r, H, t), False, True), 0, 1, 0) for n, r in (("Wq", 3072), ("Wg", 3072), ("Wk", 1024), ("Wv", 1024), ("Wr", 384))]
    g.out("z", sl(mm(R_(op.multiply(outs[0], op.sigmoid(outs[1]))), g.w("Wo", H, 3072, t), False, True), 0, 1, 0)); [g.out(f"o{i}", o) for i, o in enumerate(outs[2:])]; return g.model("m")
for p in (1, 2, 3, 4, 6, 8): bench(f"experts, input x{p}", ex(p))
for p in (1, 2, 4, 8): bench(f"attention matrices i8, input x{p}", wt(p))
bench("attention matrices i4, input x4", wt(4, i4))
