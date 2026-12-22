import sys, time, numpy as np; sys.path.insert(0, "src"); import openvino as ov, graphs as G, openvino.opset15 as op
core = ov.Core(); ctx = core.get_default_context("NPU"); N = (8, 200058); print("context methods", [m for m in dir(ctx) if not m.startswith("_")]); 
def rd(a, n=15): b = np.empty(a.shape, a.dtype); t = []; [(lambda s: (np.copyto(b, a), t.append(time.perf_counter() - s)))(time.perf_counter()) for _ in range(n)]; return a.nbytes / np.median(t) / 1e9
def wr(a, n=15): b = np.zeros(a.shape, a.dtype); t = []; [(lambda s: (np.copyto(a, b), t.append(time.perf_counter() - s)))(time.perf_counter()) for _ in range(n)]; return a.nbytes / np.median(t) / 1e9
g = G.G(); x = g.inp("x", N); g.out("y", op.multiply(x, G.C(2.))); cm = core.compile_model(g.model("m"), "NPU", {"PERFORMANCE_HINT": "LATENCY"}); r = cm.create_infer_request()
H = ctx.create_host_tensor(ov.Type.f16, ov.Shape(N)); O = ctx.create_host_tensor(ov.Type.f16, ov.Shape(N)); print(f"host tensor before use: read {rd(H.data):.1f} GB/s, write {wr(H.data):.1f}")
def run(name, i, o):
    r.set_tensor("x", i); r.set_tensor("y", o); i.data[:] = 1.5; t = []
    for _ in range(12): s = time.perf_counter(); r.infer(); t.append(time.perf_counter() - s)
    a = o.data; s = time.perf_counter(); q = a.copy(); first = a.nbytes / (time.perf_counter() - s) / 1e9; print(f"{name:34} infer {np.median(t)*1e3:.2f} ms, first read after infer {first:.1f} GB/s, repeated {rd(a):.1f}, write {wr(a):.1f}, right {bool((q == 3).all())}")
r0 = cm.create_infer_request(); a, b = r0.get_tensor("x"), r0.get_tensor("y"); run("host tensors", H, O); run("tensors the request makes itself", a, b); 
al = lambda: (lambda raw: raw[(-raw.ctypes.data) % 4096:][:int(np.prod(N)) * 2].view(np.float16).reshape(N))(np.zeros(int(np.prod(N)) * 2 + 4096, np.uint8)); p, q = al(), al(); run("ordinary page-aligned memory", ov.Tensor(p, shared_memory=True), ov.Tensor(q, shared_memory=True))
if hasattr(ctx, "create_tensor"): print(ctx.create_tensor.__doc__[:600])
