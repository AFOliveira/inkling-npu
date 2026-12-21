"""Inkling 2 Mini on the Intel NPU. One copy of the weights lives in NPU-visible memory; graphs take them as inputs."""
import json, os, sys, time, numpy as np, openvino as ov
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import graphs as G
from concurrent.futures import ThreadPoolExecutor
H, f16, NEG = 2304, np.float16, -1e4
LAYERS = list(range(18)) + list(range(6, 18)) * 2 + list(range(18, 24))      # physical layer of each of the 48 visits
class Engine:
    def __init__(s, path, ctx_len=4096, verbose=True):
        t0 = time.time(); s.core = ov.Core(); s.core.set_property({"CACHE_DIR": os.path.join(path, "blobs")}); s.ctx = s.core.get_default_context("NPU")
        s.PS, s.PF = 1023, ctx_len - 1; s.n = 0; s.time = dict(attn=0., route=0., experts=0., state=0., head=0., steps=0)
        s.load(path); t1 = time.time(); s.build(); s.reset()
        if verbose: print(f"weights {t1-t0:.1f}s, graphs+buffers {time.time()-t1:.1f}s", file=sys.stderr)
    def alloc(s, shape, t=ov.Type.f16): return s.ctx.create_host_tensor(t, ov.Shape(list(shape)))
    def read(s, f, off, n, dst):
        fd = os.open(f, os.O_RDONLY); mv = memoryview(dst).cast("B"); o = 0
        while o < n: o += os.preadv(fd, [mv[o:min(n, o + (1 << 26))]], off + o)
        os.posix_fadvise(fd, off, n, os.POSIX_FADV_DONTNEED); os.close(fd)      # the arena is the only copy we keep
    def load(s, path):
        s.idx = json.load(open(path + "/rest.json")); s.exp = json.load(open(path + "/experts.json"))["layers"]; z = np.load(path + "/scales.npz"); s.emb = np.memmap(path + "/rest.bin", f16, "r", offset=s.idx["emb"][0], shape=tuple(s.idx["emb"][2]))
        s.w, jobs = {}, []; T = {"int8": ov.Type.i8, "float16": ov.Type.f16}
        s.arena = [s.alloc([L["up"] * 128 + L["down"] * 128], ov.Type.u8) for L in s.exp]
        for l, L in enumerate(s.exp): jobs += [(path + "/experts.bin", L["offset"] + i * (L["up"] + L["down"]) * 32, (L["up"] + L["down"]) * 32, s.arena[l].data[i * (L["up"] + L["down"]) * 32:]) for i in range(4)]
        for k, (o, d, sh) in s.idx.items():
            if k == "emb": continue
            if k.endswith("gate_bias"): s.w[k] = np.fromfile(path + "/rest.bin", np.float32, 128, offset=o); continue
            s.w[k] = s.alloc(sh if len(sh) > 1 else [1] + sh, T[d]); jobs.append((path + "/rest.bin", o, s.w[k].byte_size, s.w[k].data))
        list(ThreadPoolExecutor(6).map(lambda j: s.read(*j), jobs))
        s.scales = s.alloc((24, 128, 2, H))
        s.scales.data[:, :, 0] = z["up"][..., 0]; s.scales.data[:, :, 1] = z["down"][..., 0]
        s.et = []                                                            # per layer, per expert: (up codes, up scale, down codes, down scale) views into the arena
        for l, L in enumerate(s.exp):
            a = s.arena[l].data; row = []
            for e in range(128):
                p = e * (L["up"] + L["down"]); q = p + L["up"]; sc = s.scales.data[l, e]
                row.append((ov.Tensor(a[p:q], ov.Shape([H, H]), ov.Type.i4), ov.Tensor(sc[0].reshape(H, 1), shared_memory=True), ov.Tensor(a[q:q + L["down"]], ov.Shape([H, 1152]), ov.Type.i4), ov.Tensor(sc[1].reshape(H, 1), shared_memory=True)))
            s.et.append(row)
        s.bias = np.stack([s.w[f"{l}.gate_bias"] for l in range(24)])
    def compile(s, m): return s.core.compile_model(m, "NPU", {"PERFORMANCE_HINT": "LATENCY", "NPU_COMPILER_DYNAMIC_QUANTIZATION": "YES", "NPU_TURBO": "YES"})
    def build(s):
        T = 1; cm = {(f, lp): s.compile(G.attention(T, s.PF if f else s.PS, f, lp)) for f in (False, True) for lp in (False, True)}; ce = s.compile(G.experts(T)); s.head = s.compile(G.head()).create_infer_request()
        A = lambda *sh: s.alloc(sh); hid = [A(1, H) for _ in range(49)]; s.hid = hid; zero = A(1, H); zero.data[:] = 1; one = lambda v: (lambda t: (t.data.__setitem__(slice(None), v), t)[1])(A(1, 1))
        keep = {0: one(1.), 1: one(0.)}; s.mask = {f: A(1, (s.PF if f else s.PS) + 1) for f in (False, True)}; s.proj = {}; s.E = {}; masks = {}
        def mask(v, sh):
            v = tuple(v)
            if v not in masks: masks[v] = A(*sh); masks[v].data[:] = np.array(v).reshape(sh)
            return masks[v]
        for l in range(24): s.E[l] = A(1, 16, (s.PF if l % 6 == 5 else s.PS) + 1)
        s.v = []; blocks = []; pre = None; prev = None
        for v, l in enumerate(LAYERS):
            full, bound = l % 6 == 5, l % 6 == 0; ps = (v - 18) // 12 + 1 if v >= 18 else 0; loop = 18 <= v < 42; P = s.PF if full else s.PS; src = hid[v]
            if v == 6: pre = (hid[6], list(blocks))
            if v in (18, 30): prev = (blocks[2], hid[v]); src, blocks = pre[0], list(pre[1])
            r = cm[(full, loop)].create_infer_request(); nb = len(blocks); D = dict(full=full, l=l, r=r, K=A(P, 1024), V=A(P, 1024), P=P); B = {"h": src, "keep": keep[int(bound)], "mask": s.mask[full], "bias": s.E[l], "K": D["K"], "V": D["V"]}
            for i in range(4): B[f"blk{i}"] = blocks[i] if i < nb else zero
            B["mask_attn"] = mask([0. if i < nb or i == 4 else NEG for i in range(5)], (1, 5)); B["mask_mlp"] = mask([0. if i < nb or i == 5 or (i == 4 and bound) else NEG for i in range(6)], (1, 6))
            if loop: B["bank0"], B["bank1"] = prev
            for c, w in (("k", 1024), ("v", 1024), ("a", H)): B[c + "_st"] = D[c + "_st"] = A(3, w)
            for p in r.model_inputs: n = p.any_name; r.set_tensor(n, B[n] if n in B else s.w[f"{l}.{n}"])
            for o, sh in (("k_new", (1, 1024)), ("v_new", (1, 1024)), ("k_raw", (1, 1024)), ("v_raw", (1, 1024)), ("a_raw", (1, H)), ("part", (1, H)), ("x", (1, H)), ("router", (1, 128))): D[o] = A(*sh); r.set_tensor(o, D[o])
            x = ce.create_infer_request(); D["x_r"] = x; D["m_st"] = A(3, H); D["g"] = [A(1, 1) for _ in range(8)]; D["m_raw"] = A(1, H)
            for n, t in (("x", D["x"]), ("part", D["part"]), ("m_st", D["m_st"]), ("mlp_conv", s.w[f"{l}.mlp_conv"]), ("m_raw", D["m_raw"]), ("h", hid[v + 1])): x.set_tensor(n, t)
            for i in range(8): x.set_tensor(f"g{i}", D["g"][i])
            D["np"] = {k: D[k].data for k in ("K", "V", "k_new", "v_new", "k_raw", "v_raw", "a_raw", "m_raw", "k_st", "v_st", "a_st", "m_st", "router")}; D["gn"] = [t.data for t in D["g"]]
            if bound: blocks.append(src)
            s.v.append(D)
        B = {"h": hid[48], **{f"blk{i}": blocks[i] for i in range(4)}}; assert len(blocks) == 4
        for p in s.head.model_inputs: n = p.any_name; s.head.set_tensor(n, B[n] if n in B else s.w[n])
        s.logits = A(1, 200058); s.head.set_tensor("logits", s.logits); s.pj = {l: s.w[f"{l}.proj"].data for l in range(24)}
    def reset(s):
        s.n = 0
        for D in s.v:
            for k in ("k_st", "v_st", "a_st", "m_st"): D["np"][k][:] = 0
        for f, P in ((False, s.PS), (True, s.PF)): s.mask[f].data[:] = NEG; s.mask[f].data[0, P] = 0
    def positions(s):
        """ring buffers: slot of token t is t % P, so only the distance-indexed bias rotates, never the keys and values."""
        for full, P in ((False, s.PS), (True, s.PF)):
            d = (s.n - 1 - np.arange(P)) % P + 1; m = s.mask[full].data                     # distance from the current token to the token in each slot
            if 0 < s.n <= P: m[0, s.n - 1] = 0
            for l in range(24):
                if (l % 6 == 5) == full:
                    e = s.E[l].data[0]; k = min(P, 1023); sl = (s.n - 1 - np.arange(k)) % P
                    if P > 1023: e[:, :P] = 0
                    e[:, sl] = s.pj[l][:, 1:k + 1]; e[:, P] = s.pj[l][:, 0]
    def step(s, tok, want_logits=True):
        tm, pc = s.time, time.perf_counter; t0 = pc(); s.hid[0].data[0] = s.emb[tok]; s.positions(); n = s.n; tm["state"] += pc() - t0
        for D in s.v:
            t0 = pc(); D["r"].infer(); t1 = pc(); a = D["np"]; l = D["l"]
            p = 1 / (1 + np.exp(-a["router"][0].astype(np.float32))); top = np.argpartition(p + s.bias[l], -8)[-8:]; w = p[top]; w = w * (8. / w.sum()); x = D["x_r"]; et = s.et[l]
            for i, e in enumerate(top.tolist()):
                T = et[e]; D["gn"][i][0, 0] = w[i]; x.set_tensor(f"U{i}", T[0]); x.set_tensor(f"U{i}.s", T[1]); x.set_tensor(f"D{i}", T[2]); x.set_tensor(f"D{i}.s", T[3])
            t2 = pc(); x.infer(); t3 = pc(); q = n % D["P"]; a["K"][q] = a["k_new"][0]; a["V"][q] = a["v_new"][0]
            for c in "kvam": z = a[c + "_st"]; z[0] = z[1]; z[1] = z[2]; z[2] = a[c + "_raw"][0]
            tm["attn"] += t1 - t0; tm["route"] += t2 - t1; tm["experts"] += t3 - t2; tm["state"] += pc() - t3
        s.n += 1; tm["steps"] += 1
        if want_logits: t0 = pc(); s.head.infer(); tm["head"] += pc() - t0; return np.tanh(s.logits.data[0].astype(np.float32) / 30) * 30
