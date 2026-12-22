import sys, numpy as np; sys.path.insert(0, "src"); import openvino as ov, graphs as G; from runtime import Draft, ptr
class E:                                                             # only the draft, no main model
    def __init__(s): s.core = ov.Core(); s.core.set_property({"CACHE_DIR": "models/i4cw/blobs"}); s.ctx = s.core.get_default_context("NPU")
    def alloc(s, sh, t=ov.Type.f16): return s.ctx.create_host_tensor(t, ov.Shape(list(sh)))
    def compile(s, m): return s.core.compile_model(m, "NPU", {"PERFORMANCE_HINT": "LATENCY", "NPU_COMPILER_DYNAMIC_QUANTIZATION": "YES", "NPU_TURBO": "YES"})
d = Draft(E(), "models/i4cw/draft.npz"); z = np.load("cache/gen.npz"); f = z["code_feat"].astype(np.float32); er = lambda a, b: round(float(np.linalg.norm(a.astype(np.float32) - b.astype(np.float32)) / np.linalg.norm(b.astype(np.float32))), 3)
d.add(f[:41], 0); r, b = d.req[8]; c = d.req[128][1]
for m in (1, 3, 8):
    d.reset(); d.add(f[:41], 0); d.new = [f[41:41 + m]]; x, _ = d.take(8)
    for l in range(3): b[f"ctx{l}"][:] = 0; b[f"ctx{l}"][:m] = x[l]; c[f"ctx{l}"][:m] = x[l]
    d.rope(b, "c", 41, 8); d.rope(b, "b", 41 + m, 8); d.rope(c, "c", 41, 128); b["mask"][:] = 0; r.infer(); d.req[128][0].infer()
    print("m", m, "keys", [er(b[f"kc{l}"][:m], c[f"kc{l}"][:m]) for l in range(3)], "values", [er(b[f"vc{l}"][:m], c[f"vc{l}"][:m]) for l in range(3)], "ctx", [er(b[f"ctx{l}"][:m], c[f"ctx{l}"][:m]) for l in range(3)])
print({n: v.shape for n, v in b.items()}); print("features repeated after add/take:", len(d.new)); d.reset(); d.add(f[:41], 0); d.add(f[41:42], 41); print("n", d.n, "pos", d.pos, "pending", sum(map(len, d.new)))
print("--- fresh state versus step by step")
ids = z["code_ids"].tolist(); idx = __import__("json").load(open("models/i4cw/rest.json")); emb = np.memmap("models/i4cw/rest.bin", np.float16, "r", offset=idx["emb"][0], shape=tuple(idx["emb"][2])); o = {}
def states(p):
    x, m = d.take(8) if d.new else (None, 0); mk = b["mask"][0]; mk[:] = -1e4; mk[:d.n] = 0; mk[d.P:d.P + m] = 0; mk[d.P + 8:] = 0
    for l in range(3 if m else 0): b[f"ctx{l}"][:m] = x[l]
    d.rope(b, "c", d.n, 8); d.rope(b, "b", d.pos, 8); b["x"][0] = emb[ids[p]]; b["x"][1:] = d.maskrow; r.infer(); h = b["h"].copy()
    if m: d.put(b, m)
    return h
d.maskrow = np.load("models/i4cw/draft.npz")["mask"]
d.reset(); d.add(f[:41], 0); inc = {}
for p in range(41, 53): inc[p] = states(p); d.add(f[p:p + 1], p)
kinc = [K.data[:, :52].copy() for K, _ in d.kv]
for p in (41, 42, 46, 51): d.reset(); d.add(f[:p], 0); a = states(p); a2 = states(p); print(p, "step by step vs fresh", [er(inc[p][i], a[i]) for i in range(8)], "same call twice", er(a2, a), "largest state", float(np.abs(a).max()))
print("keys in the ring", [er(kinc[l][:, :51], d.kv[l][0].data[:, :51]) for l in range(3)]); np.save("cache/fresh.npy", a)
