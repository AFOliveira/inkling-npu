"""Inkling 2 Mini on the Intel NPU. One copy of the weights lives in NPU-visible memory; graphs take them as inputs."""
import ctypes, json, os, sys, time, numpy as np, openvino as ov
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import graphs as G
from concurrent.futures import ThreadPoolExecutor
H, f16, NV, CHUNK, M = 2304, np.float16, 200058, 128, 16; NEG16 = ctypes.c_uint16(int(np.array(-1e4, f16).view(np.uint16)))
LIB = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libhost.so")); PTR = ctypes.c_void_p; L = ctypes.c_long; ptr = lambda a: a.ctypes.data
class Visit(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int64) for n in ("nb", "full", "loop", "bound")] + [(n, PTR) for n in "in_norm attn_q mlp_q mlp_norm msg_q attn_conv mlp_conv bias router down forget gain h hn".split()] + [("blk", PTR * 4), ("bank", PTR * 2)] + [(n, PTR) for n in "part a_st m_st out outn xq xk xv ar x m".split()]
for fn, at in dict(normalize=[PTR] * 2, pre_attn=[PTR, ctypes.c_int, ctypes.c_int], attn_conv=[PTR, ctypes.c_int, ctypes.c_int], mlp_conv=[PTR, ctypes.c_int, ctypes.c_int], route=[PTR, ctypes.c_int, ctypes.c_int, PTR, PTR], kv_put=[PTR, PTR, L, L, L],
                   fill_bias=[PTR, PTR, L, L, L], fill_mask=[PTR, L, L, L, L, ctypes.c_uint16], gather=[PTR, PTR, L, PTR], scatter=[PTR, PTR, PTR, L, PTR], to_half=[PTR, PTR, L]).items(): getattr(LIB, fn).argtypes = at; getattr(LIB, fn).restype = None
LAYERS = list(range(18)) + list(range(6, 18)) * 2 + list(range(18, 24))      # physical layer of each of the 48 visits
class Engine:
    def __init__(s, path, ctx_len=4096, verbose=True):
        t0 = time.time(); s.core = ov.Core(); s.core.set_property({"CACHE_DIR": os.path.join(path, "blobs")}); s.ctx = s.core.get_default_context("NPU")
        s.PS, s.PF = 1023, ctx_len - 1; s.n = 0; s.time = dict(attn=0., experts=0., host=0., head=0., steps=0); s.pool = ThreadPoolExecutor(4); s.big = None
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
        full = [l % 6 == 5 for l in LAYERS]; s.kv = {}; A = lambda *sh: s.alloc(sh); F32 = lambda a: np.ascontiguousarray(a, np.float32); s.keep = []
        s.st = [dict(k=A(3, 1024), v=A(3, 1024), a=np.zeros((3, H), np.float32), m=np.zeros((3, H), np.float32)) for _ in LAYERS]
        for v, f in enumerate(full): s.kv[v] = {P: (A(8, P, 128), A(8, P, 128)) for P in ({s.PS, s.PF} if f else {s.PS})}
        s.hw = [{k: F32(s.w[f"{l}.{k}"].data) for k in ("in_norm", "attn_q", "mlp_q", "mlp_norm", "attn_conv", "mlp_conv") + (("msg_q",) if 6 <= l < 18 else ())} for l in range(24)]
        s.rp = [np.ascontiguousarray(s.w[f"{l}.proj"].data[:, ::-1]) for l in range(24)]
        s.x1 = s.compile(G.experts(1)); s.xm = s.compile(G.experts(M, False)); s.stage = {T: s.build_stage(T) for T in (1, CHUNK)}
        s.head = s.compile(G.head_core()).create_infer_request(); s.hx, s.logits = A(1, H), A(1, NV); s.head.set_tensor("x", s.hx); s.head.set_tensor("logits", s.logits); s.head.set_tensor("Wu", s.w["Wu"]); s.head.set_tensor("Wu.s", s.w["Wu.s"])
        s.oq, s.on = F32(s.w["out_q"].data), F32(s.w["out_norm"].data); s.split = []
        for _ in range(2):
            r = s.xm.create_infer_request(); xs, ys = [A(M, H) for _ in range(8)], [A(M, H) for _ in range(8)]
            for i in range(8): r.set_tensor(f"x{i}", xs[i]); r.set_tensor(f"y{i}", ys[i])
            s.split.append((r, [ptr(x.data) for x in xs], [ptr(y.data) for y in ys]))
    def build_stage(s, T):
        A = lambda *sh: s.alloc(sh); kinds = [(False, s.PS), (True, s.PS), (True, s.PF)]; cm = {k: s.compile(G.attn_core(T, k[1], k[0])) for k in dict.fromkeys(kinds)}
        S = dict(T=T, mask={k: A(T, k[1] + T) for k in cm}, E={(l, P): A(T, 16, P + T) for l in range(24) for f, P in cm if f == (l % 6 == 5)}, v=[])
        buf = lambda: (np.ones((T, H), np.float32), np.ones((T, H), np.float32)); pair = [buf(), buf()]; hid = [buf() if v in (0, 6, 12, 18, 24, 30, 36, 42, 48) else pair[v & 1] for v in range(49)]; S["hid"] = hid
        # NPU buffers can be shared by all visits: visits run strictly one after another
        io = {n: A(T, w) for n, w in (("xq", H), ("xk", H), ("xv", H), ("ar", H), ("k_raw", 1024), ("v_raw", 1024), ("x", H), ("m", H))}; io["k_new"], io["v_new"] = A(T, 8, 128), A(T, 8, 128); part = np.zeros((T, H), np.float32)
        S["io"] = {k: t.data for k, t in io.items()}; S["acc"] = np.zeros((T, H), np.float32); S["ids"], S["ws"] = np.zeros((T, 8), np.int32), np.zeros((T, 8), np.float32); blocks = []
        for v, l in enumerate(LAYERS):
            f, bound, loop = l % 6 == 5, l % 6 == 0, 18 <= v < 42; src = hid[v]
            if v == 6: pre = (hid[6], list(blocks))
            if v in (18, 30): bank = (blocks[2][1], hid[v][1]); src, blocks = pre[0], list(pre[1])
            w = s.hw[l]; V = Visit(len(blocks), f, loop, bound); st = s.st[v]
            for k in ("in_norm", "attn_q", "mlp_q", "mlp_norm", "attn_conv", "mlp_conv") + (("msg_q",) if loop else ()): setattr(V, k, ptr(w[k]))
            for k, n in (("router", "gate"),) + ((("down", "down"), ("forget", "forget"), ("gain", "gain")) if loop else ()): setattr(V, k, ptr(s.w[f"{l}.{n}"].data))
            V.bias = ptr(s.bias[l]); V.h, V.hn, V.out, V.outn, V.part, V.a_st, V.m_st = map(ptr, (src[0], src[1], hid[v + 1][0], hid[v + 1][1], part, st["a"], st["m"]))
            for i, b in enumerate(blocks): V.blk[i] = ptr(b[1])
            if loop: V.bank[0], V.bank[1] = map(ptr, bank)
            for k in ("xq", "xk", "xv", "ar", "x", "m"): setattr(V, k, ptr(S["io"][k]))
            reqs = {}
            for (ff, P), c in cm.items():
                if ff != f: continue
                r = c.create_infer_request(); B = {**io, "K": s.kv[v][P][0], "V": s.kv[v][P][1], "k_st": st["k"], "v_st": st["v"], "mask": S["mask"][(ff, P)], "bias": S["E"][(l, P)]}
                for p in list(r.model_inputs) + list(r.model_outputs): n = p.any_name; r.set_tensor(n, B[n] if n in B else s.w[f"{l}.{n}"])
                reqs[P] = r
            D = dict(l=l, f=f, V=ctypes.byref(V), keep=V, reqs=reqs, st=(st["k"].data, st["v"].data)); S["v"].append(D)
            if T == 1:
                x = D["x"] = s.x1.create_infer_request(); D["g"] = [A(1, 1) for _ in range(8)]; D["gn"] = [g.data for g in D["g"]]; x.set_tensor("x", io["x"]); x.set_tensor("m", io["m"])
                for i in range(8): x.set_tensor(f"g{i}", D["g"][i])
            if bound: blocks.append(src)
        S["blocks"] = blocks; s.keep.append((io, part)); return S
    def reset(s):
        s.n, s.big = 0, None
        for st in s.st: st["a"][:] = 0; st["m"][:] = 0; st["k"].data[:] = 0; st["v"].data[:] = 0
    def par(s, fn, n):
        if n == 1: return fn(0, 1)
        c = -(-n // 4); list(s.pool.map(lambda a: fn(a, min(n, a + c)), range(0, n, c)))
    def bind(s, x, i, l, e): T = s.et[l][e]; x.set_tensor(f"U{i}", T[0]); x.set_tensor(f"U{i}.s", T[1]); x.set_tensor(f"D{i}", T[2]); x.set_tensor(f"D{i}.s", T[3])
    def experts_chunk(s, S, l, n):
        """group (token, expert) pairs by expert, M tokens per slot, 8 slots per call, two calls in flight"""
        ids, ws, acc = S["ids"][:n].ravel(), S["ws"][:n].ravel(), S["acc"]; acc[:n] = 0; o = np.argsort(ids, kind="stable"); tok, w, e = (o // 8).astype(np.int32), ws[o].copy(), ids[o]
        cut = np.flatnonzero(np.r_[True, e[1:] != e[:-1], True]); tasks = [(int(e[a]), i, min(i + M, b)) for a, b in zip(cut[:-1], cut[1:]) for i in range(a, b, M)]; tasks.sort(key=lambda t: t[1] - t[2])
        X = ptr(S["io"]["x"]); fly = []
        def finish():
            (r, _, ys), ts = fly.pop(0); r.wait(); [LIB.scatter(ys[i], ptr(tok) + 4 * a, ptr(w) + 4 * a, b - a, ptr(acc)) for i, (_, a, b) in enumerate(ts)]
        for j, k in enumerate(range(0, len(tasks), 8)):
            if len(fly) == 2: finish()
            u = s.split[j & 1]; ts = tasks[k:k + 8]
            for i, (ex, a, b) in enumerate(ts): LIB.gather(X, ptr(tok) + 4 * a, b - a, u[1][i]); s.bind(u[0], i, l, ex)
            u[0].start_async(); fly.append((u, ts))
        while fly: finish()
        LIB.to_half(ptr(acc), ptr(S["io"]["m"]), n * H); s.time["calls"] = s.time.get("calls", 0) + -(-len(tasks) // 8)
    def forward(s, toks, want_logits=True):
        n, T = len(toks), 1 if len(toks) == 1 else CHUNK; S = s.stage[T]; pos, tm, pc = s.n, s.time, time.perf_counter; t0 = pc(); assert pos + n <= s.PF + 1, "context full"
        big = s.PS if pos + T <= s.PS and s.big != s.PF else s.PF       # once large, stay large: only that cache is complete
        if big != s.PS and s.big != big:                                        # first time past the small window: move the full-attention caches over
            for v, D in enumerate(S["v"]):
                if D["f"]:
                    for a, b in zip(s.kv[v][s.PS], s.kv[v][s.PF]): b.data[:, :min(pos, s.PS)] = a.data[:, :min(pos, s.PS)]
        s.big = big; use = {(False, s.PS), (True, big)}
        for f, P in use: LIB.fill_mask(ptr(S["mask"][(f, P)].data), pos, T, P, 1024 if not f else 1 << 30, NEG16)
        s.par(lambda a, b: [LIB.fill_bias(ptr(S["E"][(l, big if l % 6 == 5 else s.PS)].data), ptr(s.rp[l]), pos, T, big if l % 6 == 5 else s.PS) for l in range(a, b)], 24 if T > 1 else 24)
        h, hn = S["hid"][0]; h[:n] = s.emb[toks]; [LIB.normalize(ptr(h) + 4 * H * t, ptr(hn) + 4 * H * t) for t in range(n)]; io = S["io"]; kn, vn = ptr(io["k_new"]), ptr(io["v_new"]); ids, ws = ptr(S["ids"]), ptr(S["ws"]); t = pc(); tm["host"] += t - t0
        for v, D in enumerate(S["v"]):
            V = D["V"]; s.par(lambda a, b: LIB.pre_attn(V, a, b), n); P = big if D["f"] else s.PS; t1 = pc(); D["reqs"][P].infer(); t2 = pc()
            LIB.attn_conv(V, T, n); s.par(lambda a, b: LIB.route(V, a, b, ids, ws), n); K, Vc = s.kv[v][P]; LIB.kv_put(ptr(K.data), kn, P, pos, n); LIB.kv_put(ptr(Vc.data), vn, P, pos, n)
            for st, raw in zip(D["st"], ("k_raw", "v_raw")):
                if n >= 3: st[:] = io[raw][n - 3:n]
                else: st[:3 - n] = st[n:].copy(); st[3 - n:] = io[raw][:n]
            if T == 1:
                for i, e in enumerate(S["ids"][0].tolist()): D["gn"][i][0, 0] = S["ws"][0, i]; s.bind(D["x"], i, D["l"], e)
                t3 = pc(); D["x"].infer()
            else: t3 = pc(); s.experts_chunk(S, D["l"], n)
            t4 = pc(); LIB.mlp_conv(V, T, n); t5 = pc(); tm["host"] += (t1 - t) + (t3 - t2) + (t5 - t4); tm["attn"] += t2 - t1; tm["experts"] += t4 - t3; t = t5
        s.n += n; tm["steps"] += 1
        if not want_logits: return None
        i = n - 1; st = np.stack([b[1][i] for b in S["blocks"]] + [S["hid"][48][1][i]]); a = st @ s.oq[0] / 48; a = np.exp(a - a.max()); y = (a / a.sum()) @ st; s.hx.data[0] = y / np.sqrt((y * y).mean() + 1e-6) * s.on.ravel()
        s.head.infer(); tm["head"] += pc() - t; return np.tanh(s.logits.data[0].astype(np.float32) / 30) * 30
    def prefill(s, toks):
        toks = list(toks); out = None
        while toks:
            n = min(len(toks), CHUNK) if len(toks) >= 8 else 1; out = s.forward(toks[:n], len(toks) == n); toks = toks[n:]
        return out
