import sys, time, numpy as np, openvino as ov, openvino.opset15 as op; sys.path.insert(0, "src"); import graphs
from graphs import *
core = ov.Core(); ctx = core.get_default_context("NPU")
def bench(name, m, extra=None):
    try: r = core.compile_model(m, "NPU", {"PERFORMANCE_HINT": "LATENCY", "NPU_COMPILER_DYNAMIC_QUANTIZATION": "YES", "NPU_TURBO": "YES", **(extra or {})}).create_infer_request()
    except Exception as e: print(f"{name:44} FAILED {str(e)[-120:]!r}"); return
    for p in r.model_inputs: t = ctx.create_host_tensor(p.element_type, p.shape); r.set_tensor(p.any_name, t); t.data[...] = .5 if p.element_type == ov.Type.f16 else 17
    ts = []
    for _ in range(80): t = time.perf_counter(); r.infer(); ts.append(time.perf_counter() - t)
    ts = ts[15:]; print(f"{name:44} median {np.median(ts)*1e3:5.2f}ms  p10 {np.percentile(ts,10)*1e3:5.2f}", flush=True)
def kv(P, layout, sm="cat"):
    g = G(); N = P + 1; q = g.inp("q", (8, 3, 128)); b = g.inp("b", (8, 3, N)); k1, v1 = g.inp("k1", (1, 1024)), g.inp("v1", (1, 1024)); sk = g.inp("sk", (8, 3, 1))
    if layout == "old":
        K8 = tr(rs(op.concat([g.inp("K", (P, 1024)), k1], 0), N, 8, 128), 1, 2, 0); V8 = tr(rs(op.concat([g.inp("V", (P, 1024)), v1], 0), N, 8, 128), 1, 0, 2); s = op.add(mm(q, K8), b); a = sl(op.softmax(op.concat([s, sk], 2), 2), 0, N, 2); g.out("o", mm(a, V8)); return g.model("m")
    if layout == "incl":   # the host writes nothing; cache of N slots already transposed, current token handled apart
        K8, V8 = g.inp("K", (8, 128, P)), g.inp("V", (8, P, 128) if sm != "vt" else (8, 128, P))
        s = op.concat([mm(q, K8), mm(q, rs(k1, 8, 128, 1))], 2); a = op.softmax(op.concat([op.add(s, b), sk], 2), 2)
        o = mm(sl(a, 0, P, 2), V8, False, sm == "vt"); g.out("o", op.add(o, mm(sl(a, P, N, 2), rs(v1, 8, 1, 128)))); return g.model("m")
    if layout == "kt":     # K as [8, P, 128], matmul with transpose_b
        K8, V8 = g.inp("K", (8, P, 128)), g.inp("V", (8, P, 128)); s = op.concat([mm(q, K8, False, True), mm(q, rs(k1, 8, 128, 1))], 2); a = op.softmax(op.concat([op.add(s, b), sk], 2), 2)
        g.out("o", op.add(mm(sl(a, 0, P, 2), V8), mm(sl(a, P, N, 2), rs(v1, 8, 1, 128)))); return g.model("m")
def weights(t, inp=True):
    g = G(); x = g.inp("x", (1, H)); outs = [mm(x, g.w(n, r, H, t), False, True) for n, r in (("Wq", 3072), ("Wg", 3072), ("Wk", 1024), ("Wv", 1024), ("Wr", 384))]
    g.out("z", mm(op.multiply(outs[0], op.sigmoid(outs[1])), g.w("Wo", H, 3072, t), False, True)); [g.out(f"o{i}", o) for i, o in enumerate(outs[2:])]; return g.model("m")
bench("weights i8 (27 MB)", weights(ov.Type.i8)); bench("weights i4 (14 MB)", weights(ov.Type.i4))
for P in (1023, 4095):
    bench(f"kv P={P} current layout", kv(P, "old")); bench(f"kv P={P} K[8,128,P] V[8,P,128]", kv(P, "incl")); bench(f"kv P={P} K[8,128,P] V[8,128,P]", kv(P, "incl", "vt")); bench(f"kv P={P} K[8,P,128] V[8,P,128]", kv(P, "kt"))
g = G(); x = g.inp("x", (1, H)); bl = [g.inp(f"b{i}", (1, H)) for i in range(5)]; g.out("o", rs(mix(bl, g.inp("m", (1, 5)), g.inp("q", (1, H)), 1, 1), 1, H)); bench("block residual mix", g.model("m"))
g = G(); x = g.inp("x", (1, H)); g.out("o", op.add(x, x)); bench("empty graph (call overhead)", g.model("m"))
