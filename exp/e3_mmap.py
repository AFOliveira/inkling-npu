"""Routed experts read by the NPU directly from one mmap'd file (page-aligned), random experts every call."""
import sys, os, time, mmap, numpy as np, openvino as ov, openvino.opset15 as op
H, I, K, E = 2304, 1152, 8, 128
toks, form, src = int(sys.argv[1]), sys.argv[2], sys.argv[3]   # tokens, fc|conv, mmap|copy
f16 = np.float16; W1, W2 = 2 * I * H // 2, H * I // 2; PATH = "cache/e3.bin"
os.makedirs("cache", exist_ok=True); rng = np.random.default_rng(0)
if not os.path.exists(PATH): rng.integers(0, 256, E * (W1 + W2), dtype=np.uint8).tofile(PATH)
N = E * (W1 + W2); core = ov.Core(); ctx = core.get_default_context("NPU")
if src in ("copy", "mmap"): mm = np.memmap(PATH, np.uint8, "r+")
elif src == "arena":
    HT = ctx.create_host_tensor(ov.Type.u8, ov.Shape([N])); mm = HT.data
    with open(PATH, "rb", buffering=0) as f:
        o = 0
        while o < N: o += f.readinto(memoryview(mm)[o:o + (1 << 26)])
elif src == "anon": AM = mmap.mmap(-1, N); mm = np.frombuffer(AM, np.uint8); mm[:] = np.fromfile(PATH, np.uint8)
elif src == "remote": mm = np.memmap(PATH, np.uint8, "r+")
print("base", hex(mm.ctypes.data), src); assert mm.ctypes.data % 4096 == 0 and W1 % 4096 == 0 and W2 % 4096 == 0
def par(shape, t, n):
    p = op.parameter(shape, t, name=n); p.output(0).get_tensor().set_names({n}); return p
conv = form == "conv"; c = lambda v: op.constant(np.array(v, f16))
x = par((1, H, 1, toks) if conv else (toks, H), ov.Type.f16, "x"); P = [x]; outs = []
def fc(a, w, s, rows, cols):
    if conv: return op.convolution(a, op.multiply(op.convert(w, ov.Type.f16), s), [1, 1], [0, 0], [0, 0], [1, 1])
    return op.matmul(a, op.multiply(op.convert(w, ov.Type.f16), s), False, True)
t4 = (1, 1) if conv else ()
for e in range(K):
    w1, w2 = par((2 * I, H) + t4, ov.Type.i4, f"a{e}"), par((H, I) + t4, ov.Type.i4, f"b{e}")
    s1, s2 = par((2 * I, 1) + t4, ov.Type.f16, f"sa{e}"), par((H, 1) + t4, ov.Type.f16, f"sb{e}")
    g = par((1, 1, 1, toks) if conv else (toks, 1), ov.Type.f16, f"g{e}"); P += [w1, w2, s1, s2, g]
    ga, up = op.split(fc(x, w1, s1, 2 * I, H), op.constant(1), 2).outputs()
    act = op.multiply(op.multiply(op.multiply(op.tanh(op.multiply(ga, c(.25))), c(4)), op.sigmoid(ga)), op.multiply(op.tanh(op.multiply(up, c(.04))), c(25)))
    outs.append(op.multiply(fc(act, w2, s2, H, I), g))
y = outs[0]
for o in outs[1:]: y = op.add(y, o)
cm = core.compile_model(ov.Model([y], P), "NPU", {"NPU_COMPILER_DYNAMIC_QUANTIZATION": "YES", "NPU_TURBO": "YES", "PERFORMANCE_HINT": "LATENCY"})
r = cm.create_infer_request(); X = rng.standard_normal((toks, H)).astype(f16); r.get_tensor("x").data[...] = X.T.reshape(1, H, 1, toks) if conv else X
for e in range(K):
    r.get_tensor(f"sa{e}").data[...] = 2e-3; r.get_tensor(f"sb{e}").data[...] = 2e-3; r.get_tensor(f"g{e}").data[...] = 1
def ten(off, n, shape):
    if src == "remote": return ctx.create_tensor(ov.Type.i4, ov.Shape(shape + t4), {"MEM_TYPE": "CPU_VA", "MEM_HANDLE": mm.ctypes.data + off})
    return ov.Tensor(mm[off:off + n], ov.Shape(shape + t4), ov.Type.i4)
T = [(ten(e * (W1 + W2), W1, (2 * I, H)), ten(e * (W1 + W2) + W1, W2, (H, I))) for e in range(E)]
def unpack(off, n, sh):
    b = mm[off:off + n]; q = np.stack([b & 15, b >> 4], -1).reshape(sh).astype(np.int8); return np.where(q > 7, q - 16, q).astype(np.float32) * 2e-3
def rss():
    return int(next(l for l in open("/proc/self/status") if l.startswith("RssAnon")).split()[1]) / 1e3
m0 = rss(); st, it = [], []
for k in range(120):
    ids = rng.choice(E, K, replace=False); t0 = time.perf_counter()
    for i, e in enumerate(ids):
        if src != "copy": r.set_tensor(f"a{i}", T[e][0]); r.set_tensor(f"b{i}", T[e][1])
        else: np.copyto(r.get_tensor(f"a{i}").data, T[e][0].data); np.copyto(r.get_tensor(f"b{i}").data, T[e][1].data)
    t1 = time.perf_counter(); r.infer(); t2 = time.perf_counter()
    if k >= 20: st.append(t1 - t0); it.append(t2 - t1)
o = r.get_output_tensor(0).data.astype(np.float32); o = o.reshape(H, toks).T if conv else o; ref = 0
for e in ids:
    z = X.astype(np.float32) @ unpack(e * (W1 + W2), W1, (2 * I, H)).T; a, u = z[:, :I], z[:, I:]
    ref = ref + (np.tanh(a / 4) * 4 / (1 + np.exp(-a)) * np.tanh(u / 25) * 25) @ unpack(e * (W1 + W2) + W1, W2, (H, I)).T
q = lambda v: f"{np.median(v)*1e3:.2f} (p10 {np.percentile(v,10)*1e3:.2f}, p90 {np.percentile(v,90)*1e3:.2f})"
print(f"{src} {form:4} toks={toks:2} set={q(st)}ms infer={q(it)}ms relerr={np.linalg.norm(o-ref)/np.linalg.norm(ref):.4f} anonRSS+={rss()-m0:.0f}MB", flush=True)
