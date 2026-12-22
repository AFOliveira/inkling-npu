"""NPU draft on recorded features, without loading the main model's experts: right guesses per block and time."""
import sys, time, json, numpy as np; sys.path.insert(0, "src"); import openvino as ov, graphs as G, runtime as R
class E:
    def __init__(s):
        s.core = ov.Core(); s.core.set_property({"CACHE_DIR": "models/i4cw/blobs"}); s.ctx = s.core.get_default_context("NPU"); s.time = {}; I = json.load(open("models/i4cw/rest.json")); s.emb = np.memmap("models/i4cw/rest.bin", np.float16, "r", offset=I["emb"][0], shape=tuple(I["emb"][2]))
        r = s.compile(G.head_core(8)).create_infer_request(); s.w = {}
        for k, t, a in (("Wu", ov.Type.i8, np.int8), ("Wu.s", ov.Type.f16, np.float16)): s.w[k] = s.alloc(I[k][2], t); s.w[k].data[:] = np.fromfile("models/i4cw/rest.bin", a, int(np.prod(I[k][2])), offset=I[k][0]).reshape(I[k][2]); r.set_tensor(k, s.w[k])
        x, y = s.alloc((8, 2304)), s.alloc((8, R.NV)); r.set_tensor("x", x); r.set_tensor("logits", y); s.head8 = [None, (r, x.data, y.data)]; s.t = (x, y)
    alloc = R.Engine.alloc; compile = R.Engine.compile
e = E(); d = R.Draft(e, "models/i4cw/draft.npz"); out = []
for fn in ("cache/gen.npz", "cache/gen2.npz"):
    z = np.load(fn)
    for k in [f[:-4] for f in z.files if f.endswith("_ids")]:
        ids, n0, feat = z[k + "_ids"].tolist(), int(z[k + "_np"]), z[k + "_feat"].astype(np.float32); d.reset(); d.add(feat[:n0], 0); L, t = [], []
        for p in range(n0, len(ids) - 8): t0 = time.perf_counter(); g, c = d.guess(ids[p], lambda i, v: (int(i[0]), None), lambda c: False); t.append(time.perf_counter() - t0); ok = [a == b for (a, _), b in zip(g, ids[p + 1:p + 8])]; L.append(ok.index(False) if False in ok else 7); d.add(feat[p:p + 1], p)
        out.append(f"{k} {np.mean(L[::4]):.2f}")
print("right guesses (every 4th, as in the reference):", ", ".join(out), f"| {np.median(t)*1e3:.1f} ms per block, recurrent head {e.time['chain']/e.time['draft']:.0%}")
