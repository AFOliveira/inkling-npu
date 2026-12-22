"""Static OpenVINO graphs for Inkling 2 Mini. Weights are graph inputs, so one compiled graph serves every layer of its kind."""
import numpy as np, openvino as ov, openvino.opset15 as op
H, I, NE, K, HD = 2304, 1152, 128, 8, 128
f16, F = np.float16, ov.Type.f16
C = lambda v: op.constant(np.array(v, f16)); I64 = lambda *v: op.constant(np.array(v, np.int64))
class G:
    def __init__(s): s.p, s.r = [], []
    def inp(s, name, shape, t=F):
        p = op.parameter(list(shape), t, name=name); p.output(0).get_tensor().set_names({name}); s.p.append(p); return p
    def out(s, name, x):
        x = op.convert(x, F) if x.get_output_element_type(0) != F else x; r = op.result(x); r.output(0).get_tensor().set_names({name}); s.r.append(r)
    def model(s, name): return ov.Model(s.r, s.p, name)
    def w(s, name, rows, cols, t=ov.Type.i8): return op.multiply(op.convert(s.inp(name, (rows, cols), t), F), s.inp(name + ".s", (rows, 1)))
rs = lambda x, *d: op.reshape(x, I64(*d), False); tr = lambda x, *d: op.transpose(x, I64(*d)); mm = lambda a, b, ta=False, tb=False: op.matmul(a, b, ta, tb)
def sl(x, a, b, ax): return op.slice(x, I64(a), I64(b), I64(1), I64(ax))
def rms(x, big=False):
    """x / rms(x) that stays inside fp16: big states (|x| up to hundreds) are scaled by their maximum before squaring."""
    x = op.divide(x, op.reduce_max(op.abs(x), I64(-1), True)) if big else op.multiply(x, C(.25))
    return op.divide(x, op.sqrt(op.reduce_mean(op.multiply(x, x), I64(-1), True)))
def clip(x, thr): return op.multiply(x, op.divide(C(thr), op.maximum(op.sqrt(op.reduce_sum(op.multiply(x, x), I64(-1), True)), C(thr))))
def conv(g, name, x, T, ch, taps, dyn=None):
    """causal 4-tap depthwise convolution over [state(3) | x]; taps[lag]; dyn: per-token, per-KV-head taps [T, 8, 4]."""
    c = op.concat([g.inp(name + "_st", (3, ch)), x], 0); y = None
    for lag in range(4):
        z = sl(c, 3 - lag, 3 - lag + T, 0); t = op.multiply(z, sl(taps, lag, lag + 1, 0))
        if dyn is not None: t = op.add(t, rs(op.multiply(rs(z, T, 8, ch // 8), sl(dyn, lag, lag + 1, 2)), T, ch))
        y = t if y is None else op.add(y, t)
    return op.multiply(op.add(y, x), C((9 if dyn is not None else 5) ** -.5))
def mix(states, mask, q, T, nq):
    """attention residual: softmax over normalised states [T, n, H] with learned queries [nq, H] -> [T, nq, H]"""
    n = len(states); S = rms(op.concat([rs(s, T, 1, H) for s in states], 1) if n > 1 else rs(states[0], T, 1, H), True)
    a = op.multiply(mm(S, q, False, True), C(1 / 48)); a = op.add(a, rs(mask, 1, n, 1)) if mask is not None else a
    return mm(op.softmax(a, 1), S, True, False)
def attention(T, P, full, loop):
    """One layer visit up to the router. P past keys/values are read; the current T are appended by the host."""
    g = G(); nq = 3 if full else 1; N = P + T
    h = g.inp("h", (T, H)); blk = [g.inp(f"blk{i}", (T, H)) for i in range(4)]; keep = g.inp("keep", (1, 1))
    x = mix(blk + [h], g.inp("mask_attn", (1, 5)), g.inp("attn_q", (nq, H)), T, nq); xs = [rs(sl(x, i, i + 1, 1), T, H) for i in range(nq)] * (3 // nq)
    if loop:
        ms = mix([g.inp("bank0", (T, H)), g.inp("bank1", (T, H))], None, g.inp("msg_q", (4, H)), T, 4); dn, fg, gn = g.inp("down", (4, 64, 2 * H)), g.inp("forget", (4, H, 64)), g.inp("gain", (4, H, 64))
        def gate(y, i):
            m = rs(sl(ms, i, i + 1, 1), T, H); pick = lambda w, a, b: rs(sl(w, i, i + 1, 0), a, b)
            z = mm(op.concat([rms(y), rms(m)], 1), pick(dn, 64, 2 * H), False, True); a, b = (op.tanh(mm(z, pick(w, H, 64), False, True)) for w in (fg, gn))
            return op.add(op.multiply(op.subtract(C(1), a), y), op.multiply(b, m))
        xs = [gate(y, i) for i, y in enumerate(xs)]
    nw = g.inp("in_norm", (nq, H)); same = not full and not loop; norm = lambda i: op.multiply(rms(xs[i]), sl(nw, i, i + 1, 0) if full else nw)
    xq = norm(0); xk, xv = (xq, xq) if same else (norm(1), norm(2))
    q = clip(op.multiply(rs(mm(xq, g.w("Wq", 24 * HD, H), False, True), T, 24, HD), rs(g.inp("qs", (24, HD)), 1, 24, HD)), 512 ** .5)
    dyn = lambda c, y: rs(mm(y, g.inp(c + "_dyn", (32, H)), False, True), T, 8, 4) if full else None
    kr, vr = mm(xk, g.w("Wk", 1024, H), False, True), mm(xv, g.w("Wv", 1024, H), False, True)
    k = rs(clip(rs(conv(g, "k", kr, T, 1024, g.inp("k_conv", (4, 1024)), dyn("k", xk)), T, 8, HD), 512 ** .5), T, 1024)
    v = rs(rms(rs(conv(g, "v", vr, T, 1024, g.inp("v_conv", (4, 1024)), dyn("v", xv)), T, 8, HD)), T, 1024)
    Kc, Vc = op.concat([g.inp("K", (P, 1024)), k], 0), op.concat([g.inp("V", (P, 1024)), v], 0)
    Q8 = rs(tr(rs(q, T, 8, 3, HD), 1, 0, 2, 3), 8, 3 * T, HD); K8 = tr(rs(Kc, N, 8, HD), 1, 2, 0); V8 = tr(rs(Vc, N, 8, HD), 1, 0, 2)
    rel = clip(op.multiply(rs(mm(xq, g.w("Wr", 384, H), False, True), T, 24, 16), rs(g.inp("rs", (24, 16)), 1, 24, 16)), 8.)
    bias = op.add(mm(rel, g.inp("bias", (T, 16, N))), rs(g.inp("mask", (T, N)), T, 1, N))                     # [T, 24, N]
    perm = lambda b, n: rs(tr(rs(b, T, 8, 3, n), 1, 0, 2, 3), 8, 3 * T, n)
    s = op.add(op.multiply(mm(Q8, K8), C(128 ** -.5)), perm(bias, N)); snk = perm(rs(mm(xq, g.inp("sink", (24, H)), False, True), T, 24, 1), 1)
    a = sl(op.softmax(op.concat([s, snk], 2), 2), 0, N, 2)
    o = rs(tr(rs(mm(a, V8), 8, T, 3, HD), 1, 0, 2, 3), T, 24 * HD)
    ar = mm(op.multiply(o, op.sigmoid(mm(xq, g.w("Wg", 24 * HD, H), False, True))), g.w("Wo", H, 24 * HD), False, True)
    part = op.add(conv(g, "a", ar, T, H, g.inp("attn_conv", (4, H))), op.multiply(h, keep))
    y = rs(mix(blk + [h, part], g.inp("mask_mlp", (1, 6)), g.inp("mlp_q", (1, H)), T, 1), T, H)
    if loop: y = gate(y, 3)
    y = op.multiply(rms(y), g.inp("mlp_norm", (1, H)))
    for n, z in (("k_new", k), ("v_new", v), ("k_raw", kr), ("v_raw", vr), ("a_raw", ar), ("part", part), ("x", y), ("router", mm(y, g.inp("gate", (NE, H)), False, True))): g.out(n, z)
    return g.model(f"attn_T{T}_P{P}_{'full' if full else 'slide'}{'_loop' if loop else ''}")
def attn_core(T, P, full, wt=ov.Type.i8):
    """Matrix part of attention: normalised q/k/v inputs in, raw attention output and new keys/values out. Cache layout [8, P, 128]."""
    g = G(); N = P + T; xq, xk, xv = (g.inp(n, (T, H)) for n in ("xq", "xk", "xv"))
    q = clip(op.multiply(rs(mm(xq, g.w("Wq", 24 * HD, H, wt), False, True), T, 24, HD), rs(g.inp("qs", (24, HD)), 1, 24, HD)), 512 ** .5)
    dyn = lambda c, y: rs(mm(y, g.inp(c + "_dyn", (32, H)), False, True), T, 8, 4) if full else None
    kr, vr = mm(xk, g.w("Wk", 1024, H), False, True), mm(xv, g.w("Wv", 1024, H), False, True)
    k = clip(rs(conv(g, "k", kr, T, 1024, g.inp("k_conv", (4, 1024)), dyn("k", xk)), T, 8, HD), 512 ** .5); v = rms(rs(conv(g, "v", vr, T, 1024, g.inp("v_conv", (4, 1024)), dyn("v", xv)), T, 8, HD))
    Q8 = rs(tr(rs(q, T, 8, 3, HD), 1, 0, 2, 3), 8, 3 * T, HD); k8, v8 = tr(k, 1, 0, 2), tr(v, 1, 0, 2)
    rel = clip(op.multiply(rs(mm(xq, g.w("Wr", 384, H), False, True), T, 24, 16), rs(g.inp("rs", (24, 16)), 1, 24, 16)), 8.)
    bias = op.add(mm(rel, g.inp("bias", (T, 16, N))), rs(g.inp("mask", (T, N)), T, 1, N)); perm = lambda b, n: rs(tr(rs(b, T, 8, 3, n), 1, 0, 2, 3), 8, 3 * T, n)
    s = op.multiply(op.concat([mm(Q8, g.inp("K", (8, P, HD)), False, True), mm(Q8, k8, False, True)], 2), C(128 ** -.5))
    a = op.softmax(op.concat([op.add(s, perm(bias, N)), perm(rs(mm(xq, g.inp("sink", (24, H)), False, True), T, 24, 1), 1)], 2), 2)
    o = op.add(mm(sl(a, 0, P, 2), g.inp("V", (8, P, HD))), mm(sl(a, P, N, 2), v8)); o = rs(tr(rs(o, 8, T, 3, HD), 1, 0, 2, 3), T, 24 * HD)
    g.out("ar", mm(op.multiply(o, op.sigmoid(mm(xq, g.w("Wg", 24 * HD, H, wt), False, True))), g.w("Wo", H, 24 * HD, wt), False, True))
    for n, z in (("k_new", k), ("v_new", v), ("k_raw", kr), ("v_raw", vr)): g.out(n, z)
    return g.model(f"attn_T{T}_P{P}_{'full' if full else 'slide'}")
def act(z, ax=1):
    ga, up = op.split(z, op.constant(ax), 2).outputs()
    return op.multiply(op.multiply(op.multiply(op.tanh(op.multiply(ga, C(.25))), C(4)), op.sigmoid(ga)), op.multiply(op.tanh(op.multiply(up, C(.04))), C(25)))
def experts(T, shared=True, rep=4):
    """K routed experts. shared (decode): one token through all of them, weighted sum; repeating the row `rep` times makes the compiler
    split the weights across the NPU tiles better (1.5 -> 1.2 ms). Not shared (prefill): each expert gets its own T rows."""
    g = G(); x = g.inp("x", (T, H)) if shared else None; x = op.concat([x] * rep, 0) if shared and rep > 1 else x; tot = None
    for e in range(K):
        y = mm(act(mm(x if shared else g.inp(f"x{e}", (T, H)), g.w(f"U{e}", 2 * I, H, ov.Type.i4), False, True)), g.w(f"D{e}", H, I, ov.Type.i4), False, True)
        if shared: y = op.multiply(y, g.inp(f"g{e}", (1, 1))); tot = y if tot is None else op.add(tot, y)
        else: g.out(f"y{e}", y)
    if shared: g.out("m", sl(tot, 0, T, 0) if rep > 1 else tot)
    return g.model(f"experts_T{T}{'' if shared else '_split'}")
def experts_multi(T, K):
    """K distinct experts, each applied to all T tokens; g{e} [T, 1] holds the routing weights (0 where a token did not pick the expert).
    One packed tensor per expert, sliced in the graph, would save binding time but runs 60 times slower."""
    g = G(); x = g.inp("x", (T, H)); tot = None
    for e in range(K):
        y = op.multiply(mm(act(mm(x, g.w(f"U{e}", 2 * I, H, ov.Type.i4), False, True)), g.w(f"D{e}", H, I, ov.Type.i4), False, True), g.inp(f"g{e}", (T, 1))); tot = y if tot is None else op.add(tot, y)
    g.out("m", tot); return g.model(f"experts_T{T}_K{K}")
def draft(P, B=8, wt=ov.Type.i4, FF=9216):
    """The checkpoint's DSpark block drafter: B slots (last token, then masks) attend to the main model's states (K{l}, V{l} [8, P, 128], from
    draft_context) and to each other. Returns the normalised block states. New context must go through the cache: computing its keys in this
    same graph and joining them to the block's gives wrong states on this compiler, although the keys themselves come out right."""
    g = G(); x = g.inp("x", (B, H)); N = P + B; c, s = g.inp("b.cos", (B, 1, 64)), g.inp("b.sin", (B, 1, 64)); mask = rs(g.inp("mask", (1, N)), 1, 1, N)
    def rope(y): a, b = op.split(y, op.constant(2), 2).outputs(); return op.concat([op.subtract(op.multiply(a, c), op.multiply(b, s)), op.add(op.multiply(b, c), op.multiply(a, s))], 2)
    for l in range(3):
        w = lambda n, r, c, y: mm(y, g.w(f"{l}.{n}", r, c, wt), False, True); nm = lambda n, d: g.inp(f"{l}.{n}", (1, d)); hd = lambda y, t, h: rs(y, t, h, HD)
        y = op.multiply(rms(x, True), nm("n1", H)); q = rope(op.multiply(rms(hd(w("q", 3072, H, y), B, 24)), rs(nm("qn", HD), 1, 1, HD))); k = rope(op.multiply(rms(hd(w("k", 1024, H, y), B, 8)), rs(nm("kn", HD), 1, 1, HD))); v = hd(w("v", 1024, H, y), B, 8)
        t3 = lambda a: tr(a, 1, 0, 2); Q8 = rs(tr(rs(q, B, 8, 3, HD), 1, 0, 2, 3), 8, 3 * B, HD); kn, vn = t3(k), t3(v)
        a = op.softmax(op.add(op.multiply(op.concat([mm(Q8, g.inp(f"K{l}", (8, P, HD)), False, True), mm(Q8, kn, False, True)], 2), C_(128 ** -.5)), mask), 2)
        o = op.add(mm(sl(a, 0, P, 2), g.inp(f"V{l}", (8, P, HD))), mm(sl(a, P, N, 2), vn)); o = rs(tr(rs(o, 8, B, 3, HD), 1, 0, 2, 3), B, 3072); x = op.add(x, w("o", H, 3072, o))
        y = op.multiply(rms(x, True), nm("n2", H)); x = op.add(x, w("dn", H, FF, op.multiply(op.swish(w("gt", FF, H, y), C_(1.)), w("up", FF, H, y))))
    g.out("h", op.multiply(rms(x, True), g.inp("norm", (1, H)))); return g.model(f"draft_P{P}")
C_ = C
def draft_context(C, wt=ov.Type.i4):
    """only the draft's keys and values for C tokens of the main model's states (prompts)"""
    g = G(); cos, sin = g.inp("c.cos", (C, 1, 64)), g.inp("c.sin", (C, 1, 64))
    for l in range(3):
        cx = g.inp(f"ctx{l}", (C, H)); w = lambda n: rs(mm(cx, g.w(f"{l}.{n}", 1024, H, wt), False, True), C, 8, HD); a, b = op.split(op.multiply(rms(w("kc")), rs(g.inp(f"{l}.knc", (1, HD)), 1, 1, HD)), op.constant(2), 2).outputs()
        g.out(f"kc{l}", op.concat([op.subtract(op.multiply(a, cos), op.multiply(b, sin)), op.add(op.multiply(b, cos), op.multiply(a, sin))], 2)); g.out(f"vc{l}", w("vc"))
    return g.model(f"draft_context_C{C}")
def head():
    g = G(); h = g.inp("h", (1, H)); blk = [g.inp(f"blk{i}", (1, H)) for i in range(4)]
    y = op.multiply(rms(rs(mix(blk + [h], None, g.inp("out_q", (1, H)), 1, 1), 1, H)), g.inp("out_norm", (1, H))); g.out("logits", mm(y, g.w("Wu", 200058, H), False, True)); return g.model("head")
def head_core(T=1):
    g = G(); g.out("logits", mm(g.inp("x", (T, H)), g.w("Wu", 200058, H), False, True)); return g.model("head_core")
