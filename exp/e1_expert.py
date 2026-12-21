"""Gate experiment: 8 routed Inkling experts per token, i4 weights passed as runtime inputs vs baked constants."""
import sys, time, numpy as np, openvino as ov, openvino.opset15 as op
H, I, K = 2304, 1152, 8
mode, group, toks = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])   # const|input, 0=channel-wise, tokens
dev = sys.argv[4] if len(sys.argv) > 4 else "NPU"
rng = np.random.default_rng(0)
f16 = np.float16
def pack(a):  # int8 in [-8,7] -> i4 tensor
    u = (a.reshape(-1).astype(np.int8) & 15).astype(np.uint8)
    b = np.ascontiguousarray((u[0::2] | (u[1::2] << 4)).astype(np.uint8)); KEEP.append(b)
    return ov.Tensor(b, a.shape, ov.Type.i4)
params, feeds, KEEP = [], {}, []
def weight(name, rows, cols):
    if group:
        shp, ss = (rows, cols // group, group), (rows, cols // group, 1)
    else:
        shp, ss = (rows, cols), (rows, 1)
    q = rng.integers(-7, 8, shp, dtype=np.int8); s = (rng.uniform(.5, 1.5, ss) * 2e-3).astype(f16)
    if mode == "const":
        w, sc = op.constant(pack(q)), op.constant(s)
    else:
        w = op.parameter(shp, ov.Type.i4, name=name + "_w"); sc = op.parameter(ss, ov.Type.f16, name=name + "_s")
        for p, v in ((w, pack(q)), (sc, ov.Tensor(s))):
            p.output(0).get_tensor().set_names({p.get_friendly_name()}); params.append(p); feeds[p.get_friendly_name()] = v
    d = op.multiply(op.convert(w, ov.Type.f16), sc)
    if group: d = op.reshape(d, np.array([rows, cols], np.int64), False)
    return d, (q.astype(np.float32) * s.astype(np.float32)).reshape(rows, cols)
x = op.parameter((toks, H), ov.Type.f16, name="x"); g = op.parameter((toks, K), ov.Type.f16, name="g")
for p in (x, g): p.output(0).get_tensor().set_names({p.get_friendly_name()})
X = rng.standard_normal((toks, H)).astype(f16); G = np.full((toks, K), 1.0, f16)
out, ref = None, 0
for e in range(K):
    w1, r1 = weight(f"e{e}up", 2 * I, H); w2, r2 = weight(f"e{e}dn", H, I)
    gu = op.matmul(x, w1, False, True)
    ga, up = op.split(gu, op.constant(1), 2).outputs()
    c = lambda v: op.constant(np.array(v, f16))
    act = op.multiply(op.multiply(op.multiply(op.tanh(op.multiply(ga, c(.25))), c(4)), op.sigmoid(ga)), op.multiply(op.tanh(op.multiply(up, c(.04))), c(25)))
    y = op.multiply(op.matmul(act, w2, False, True), op.slice(g, op.constant([e]), op.constant([e + 1]), op.constant([1]), op.constant([1])))
    out = y if out is None else op.add(out, y)
    r = X.astype(np.float32) @ r1.T; a, u = r[:, :I], r[:, I:]
    ref = ref + (np.tanh(a / 4) * 4 / (1 + np.exp(-a)) * np.tanh(u / 25) * 25) @ r2.T
m = ov.Model([out], [x, g] + params, "experts")
core = ov.Core(); cfg = {"PERFORMANCE_HINT": "LATENCY"}
if dev == "NPU":
    cfg.update({"NPU_COMPILER_DYNAMIC_QUANTIZATION": "YES", "NPU_TURBO": "YES"}) if mode == "input" else cfg.update({"NPU_TURBO": "YES"})
t = time.time(); cm = core.compile_model(m, dev, cfg); tc = time.time() - t
r = cm.create_infer_request(); ("zc" in sys.argv) or (r.set_tensor("x", ov.Tensor(X)), r.set_tensor("g", ov.Tensor(G)))
ZC = "zc" in sys.argv
for k, v in feeds.items():
    if ZC: np.copyto(r.get_tensor(k).data, v.data)   # write into the plugin's own (device-visible) buffer
    else: r.set_tensor(k, v)
if ZC: r.get_tensor("x").data[...] = X; r.get_tensor("g").data[...] = G
r.infer(); ts = []
for _ in range(30): t = time.perf_counter(); r.infer(); ts.append(time.perf_counter() - t)
o = r.get_output_tensor(0).data.astype(np.float32); ms = np.median(ts) * 1e3
gb = K * (2 * I * H + H * I) / 2 / 1e9
print(f"{dev} {mode:5}{' zc' if ZC else '   '} group={group or 'CW':>3} toks={toks:3} compile={tc:6.1f}s infer={ms:7.2f}ms  weights={gb*1e3:.0f}MB -> {gb/(ms/1e3):5.1f} GB/s  relerr={np.linalg.norm(o-ref)/np.linalg.norm(ref):.4f}", flush=True)
