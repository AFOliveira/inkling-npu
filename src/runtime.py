"""Inkling 2 Mini on the Intel NPU. One copy of the weights lives in NPU-visible memory; graphs take them as inputs."""
import fcntl, os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")               # NumPy's own threads spin and slow the helper threads down; must precede NumPy
import ctypes, json, sys, time, numpy as np, openvino as ov
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import graphs as G
os.environ.setdefault("GOMP_SPINCOUNT", "20000")                             # helper threads go to sleep soon after each short burst
from concurrent.futures import ThreadPoolExecutor
H, f16, NV, CHUNK, M = 2304, np.float16, 200058, 128, 16; FEW = (4, 8); KS = (8, 12, 16, 20, 24, 28, 32, 40)   # token batches with a late commit; experts per call
SLOTS = [(f"U{i}", f"D{i}") for i in range(40)]; NEG16 = ctypes.c_uint16(int(np.array(-1e4, f16).view(np.uint16)))
LIB = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libhost.so")); PTR = ctypes.c_void_p; L = ctypes.c_long; ptr = lambda a: a.ctypes.data
class Visit(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int64) for n in ("nb", "full", "loop", "bound")] + [(n, PTR) for n in "in_norm attn_q mlp_q mlp_norm msg_q attn_conv mlp_conv bias router down forget gain h hn".split()] + [("blk", PTR * 4), ("bank", PTR * 2)] + [(n, PTR) for n in "part a_st m_st out outn xq xk xv ar x m fg".split()]
for fn, at in dict(normalize=[PTR] * 2, pre_attn=[PTR, ctypes.c_int, ctypes.c_int], attn_conv=[PTR, ctypes.c_int, ctypes.c_int], mlp_conv=[PTR, ctypes.c_int, ctypes.c_int], route=[PTR, ctypes.c_int, ctypes.c_int, PTR, PTR], kv_put=[PTR, PTR, L, L, L],
                   fill_bias=[PTR, PTR, L, L, L], fill_mask=[PTR, L, L, L, L, ctypes.c_uint16], gather=[PTR, PTR, L, PTR], scatter=[PTR, PTR, PTR, L, PTR], to_half=[PTR, PTR, L], pre_attn_few=[PTR, ctypes.c_int], route_few=[PTR, ctypes.c_int, PTR, PTR], prep_start=[PTR] + [ctypes.c_int] * 3, prep_reset=[],
                   put_gates=[PTR, ctypes.c_int, ctypes.c_int, ctypes.c_int, PTR], sum16=[PTR, PTR, L], put_scales=[PTR, PTR, ctypes.c_int, PTR], top16=[PTR, L, ctypes.c_int, PTR, PTR]).items(): getattr(LIB, fn).argtypes = at; getattr(LIB, fn).restype = None
LIB.plan.argtypes, LIB.plan.restype = [PTR, PTR, ctypes.c_int, PTR, PTR], ctypes.c_int
LIB.pack_experts.argtypes, LIB.int4_rows.argtypes = [PTR, PTR, L], [PTR, PTR, L, L, ctypes.c_int, PTR]
LIB.draft_rows.argtypes = [PTR, L, L, PTR]
LIB.int4_pack.argtypes = [PTR, PTR, PTR, L, L, ctypes.c_int, PTR]
LIB.likely.argtypes, LIB.draft_likely.argtypes = [PTR, L, PTR, L, ctypes.c_int, ctypes.c_int, PTR, PTR], [PTR] * 7 + [ctypes.c_int, ctypes.c_int, PTR, PTR]
LAYERS = list(range(18)) + list(range(6, 18)) * 2 + list(range(18, 24))      # physical layer of each of the 48 visits
TAPS = {5: 0, 23: 1, 41: 2}                                                  # visits whose input states the draft model reads; its 4th input is the final norm output
class NoMemory(MemoryError): pass                                             # the model itself does not fit
NEED = 15 << 30                                                              # free memory an engine starts with: it takes 14 GB
def available():
    """bytes that programs can still get without swapping"""
    return next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) * 1024
def claim(path):
    """Two engines at once use up the memory of a 32 GB laptop, and the system then closes other programs. So they load one after the other, and only if there is room. Returns the lock, to be closed after loading"""
    f = open(path + "/lock", "w"); fcntl.lockf(f, fcntl.LOCK_EX); end = time.time() + 5
    while available() < NEED:                                                # an engine that has just ended may still be giving its memory back
        if time.time() > end: f.close(); raise NoMemory(f"the model needs {NEED >> 30} GB of free memory and there are {available() / 2**30:.1f} GB. Is another inkling running? Otherwise close something large")
        time.sleep(.2)
    return f
class NoRoom(RuntimeError): pass                                             # not enough memory for a longer conversation; what is there stays usable
class Engine:
    BATCH, T1, COST, DRAFT, WIDE = 128, .2, (1, 1.42, 1.62, 1.8, 2., 2.15, 2.3, 2.46), .17, {}              # time for a batch of n tokens, and for a draft, relative to one token (measured)
    marks = ()                                                               # positions rewind() can go back to: none here
    def __init__(s, path, ctx_len=4096, verbose=True, draft=True):
        t0 = time.time(); lock = claim(path); s.core = ov.Core(); s.core.set_property({"CACHE_DIR": os.path.join(path, "blobs")}); s.ctx = s.core.get_default_context("NPU")
        s.P0, s.PS, s.PF = 511, 1023, ctx_len - 1; s.n = 0; s.time = dict(attn=0., experts=0., host=0., head=0., steps=0); s.pool = ThreadPoolExecutor(4); s.level = 0; s.trace = s.draft = None; s.ex, s.gw = np.zeros(128, np.int32), np.zeros((128, 8), np.float32)
        s.load(path); t1 = time.time(); s.build(); s.reset()
        s.draft = Draft(s, path + "/draft.npz") if draft and os.path.exists(path + "/draft.npz") else None; lock.close()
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
        s.scales_at = [ptr(s.scales.data) + l * 128 * 2 * H * 2 for l in range(24)]; s.scales.data[:, :, 0] = z["up"][..., 0]; s.scales.data[:, :, 1] = z["down"][..., 0]
        s.et = []                                                            # per layer, per expert: (up codes, down codes) views into the arena
        for l, L in enumerate(s.exp):
            a = s.arena[l].data; row = []
            for e in range(128):
                p = e * (L["up"] + L["down"]); q = p + L["up"]
                row.append((ov.Tensor(a[p:q], ov.Shape([H, H]), ov.Type.i4), ov.Tensor(a[q:q + L["down"]], ov.Shape([H, 1152]), ov.Type.i4)))
            s.et.append(row)
        s.bias = np.stack([s.w[f"{l}.gate_bias"] for l in range(24)])
    def compile(s, m): return s.core.compile_model(m, "NPU", {"PERFORMANCE_HINT": "LATENCY", "NPU_COMPILER_DYNAMIC_QUANTIZATION": "YES", "NPU_TURBO": "YES"})
    def build(s):
        full = [l % 6 == 5 for l in LAYERS]; s.kv = {}; A = lambda *sh: s.alloc(sh); F32 = lambda a: np.ascontiguousarray(a, np.float32); s.keep = []
        s.am = np.zeros((48, 2, 3, H), np.float32); s.st = [dict(k=A(3, 1024), v=A(3, 1024), a=s.am[v, 0], m=s.am[v, 1]) for v in range(48)]      # last 3 inputs of the short convolutions
        for v, f in enumerate(full): s.kv[v] = {P: (A(8, P, 128), A(8, P, 128)) for P in ((s.P0, s.PS, s.PF) if f else (s.P0, s.PS))}
        s.hw = [{k: F32(s.w[f"{l}.{k}"].data) for k in ("in_norm", "attn_q", "mlp_q", "mlp_norm", "attn_conv", "mlp_conv") + (("msg_q",) if 6 <= l < 18 else ())} for l in range(24)]
        s.fg = [np.ascontiguousarray(np.stack([s.w[f"{l}.forget"].data, s.w[f"{l}.gain"].data], 1).reshape(4, 2, H // 16, 16, 64).transpose(0, 1, 2, 4, 3)) if 6 <= l < 18 else None for l in range(24)]
        s.rp = [np.ascontiguousarray(s.w[f"{l}.proj"].data[:, ::-1]) for l in range(24)]
        s.x1 = s.compile(G.experts(1)); s.xm = s.compile(G.experts(M, False)); s.stage = {T: s.build_stage(T) for T in (1, *FEW, CHUNK)}
        s.head = s.compile(G.head_core()).create_infer_request(); s.hx, s.logits = A(1, H), A(1, NV); s.head.set_tensor("x", s.hx); s.head.set_tensor("logits", s.logits); s.head.set_tensor("Wu", s.w["Wu"]); s.head.set_tensor("Wu.s", s.w["Wu.s"])
        hm = s.compile(G.head_core(8)); s.head8 = []                         # one for checking guesses, one for making them
        for _ in range(2): r = hm.create_infer_request(); x, y = A(8, H), A(8, NV); r.set_tensor("x", x); r.set_tensor("logits", y); r.set_tensor("Wu", s.w["Wu"]); r.set_tensor("Wu.s", s.w["Wu.s"]); s.head8.append((r, x.data, y.data))
        s.oq, s.on = F32(s.w["out_q"].data), F32(s.w["out_norm"].data); s.split = []
        for _ in range(2):
            r = s.xm.create_infer_request(); xs, ys = [A(M, H) for _ in range(8)], [A(M, H) for _ in range(8)]
            for i in range(8): r.set_tensor(f"x{i}", xs[i]); r.set_tensor(f"y{i}", ys[i])
            s.split.append((r, s.scale_buf(r, 8), [ptr(x.data) for x in xs], [ptr(y.data) for y in ys]))
    def build_stage(s, T):
        A = lambda *sh: s.alloc(sh); kinds = [(False, s.P0), (True, s.P0), (False, s.PS), (True, s.PS), (True, s.PF)]; cm = {k: s.compile(G.attn_core(T, k[1], k[0])) for k in dict.fromkeys(kinds)}
        S = dict(T=T, mask={k: A(T, k[1] + T) for k in cm}, E={(l, P): A(T, 16, P + T) for l in range(24) for f, P in cm if f == (l % 6 == 5)}, v=[])
        buf = lambda: (np.ones((T, H), np.float32), np.ones((T, H), np.float32)); pair = [buf(), buf()]; hid = [buf() if v in (0, 6, 12, 18, 24, 30, 36, 42, 48) else pair[v & 1] for v in range(49)]; S["hid"], S["feat"] = hid, np.zeros((T, 4, H), np.float32)
        # NPU buffers can be shared by all visits: visits run strictly one after another. FEW: outputs are kept per visit until commit() knows how many tokens stay
        io = {n: A(T, w) for n, w in (("xq", H), ("xk", H), ("xv", H), ("ar", H), ("k_raw", 1024), ("v_raw", 1024), ("x", H), ("m", H))}; io["k_new"], io["v_new"] = A(T, 8, 128), A(T, 8, 128); part = np.zeros((T, H), np.float32)
        S["io"] = {k: t.data for k, t in io.items()}; S["acc"] = np.zeros((T, H), np.float32); S["ids"], S["ws"] = np.zeros((T, 8), np.int32), np.zeros((T, 8), np.float32); blocks = []; names = ("ar", "m", "k_raw", "v_raw", "k_new", "v_new"); per = [{n: A(*io[n].shape) for n in names} if T in FEW else {n: io[n] for n in names} for _ in LAYERS]
        if T in FEW:
            S["K"] = {}
            for K in KS:
                c = s.compile(G.experts_multi(T, K))
                r = c.create_infer_request(); gb = A(K, T); g = [ov.Tensor(gb.data[i].reshape(T, 1), shared_memory=True) for i in range(K)]; m = A(T, H); r.set_tensor("x", io["x"]); r.set_tensor("m", m); [r.set_tensor(f"g{i}", t) for i, t in enumerate(g)]; S["K"][K] = (r, ptr(gb.data), ptr(m.data), s.scale_buf(r, K), (g, gb, m))
        for v, l in enumerate(LAYERS):
            f, bound, loop = l % 6 == 5, l % 6 == 0, 18 <= v < 42; src = hid[v]
            if v == 6: pre = (hid[6], list(blocks))
            if v in (18, 30): bank = (blocks[2][1], hid[v][1]); src, blocks = pre[0], list(pre[1])
            w = s.hw[l]; V = Visit(len(blocks), f, loop, bound); st = s.st[v]
            for k in ("in_norm", "attn_q", "mlp_q", "mlp_norm", "attn_conv", "mlp_conv") + (("msg_q",) if loop else ()): setattr(V, k, ptr(w[k]))
            for k, n in (("router", "gate"),) + ((("down", "down"), ("forget", "forget"), ("gain", "gain")) if loop else ()): setattr(V, k, ptr(s.w[f"{l}.{n}"].data))
            if loop: V.fg = ptr(s.fg[l])
            V.bias = ptr(s.bias[l]); V.h, V.hn, V.out, V.outn, V.part, V.a_st, V.m_st = map(ptr, (src[0], src[1], hid[v + 1][0], hid[v + 1][1], part, st["a"], st["m"]))
            for i, b in enumerate(blocks): V.blk[i] = ptr(b[1])
            if loop: V.bank[0], V.bank[1] = map(ptr, bank)
            for k in ("xq", "xk", "xv", "x"): setattr(V, k, ptr(S["io"][k]))
            for k in ("ar", "m"): setattr(V, k, ptr(per[v][k].data))
            reqs = {}
            for (ff, P), c in cm.items():
                if ff != f: continue
                r = c.create_infer_request(); B = {**io, **per[v], "K": s.kv[v][P][0], "V": s.kv[v][P][1], "k_st": st["k"], "v_st": st["v"], "mask": S["mask"][(ff, P)], "bias": S["E"][(l, P)]}
                for p in list(r.model_inputs) + list(r.model_outputs): n = p.any_name; r.set_tensor(n, B[n] if n in B else s.w[f"{l}.{n}"])
                reqs[P] = r
            D = dict(l=l, f=f, src=src[0], V=ctypes.byref(V), keep=V, reqs=reqs, st=(st["k"].data, st["v"].data), o={k: t.data for k, t in per[v].items()}); S["v"].append(D)
            if T == 1:
                x = D["x"] = s.x1.create_infer_request(); D["buf"] = s.scale_buf(x, 8); D["at"] = [-1 - i for i in range(8)]; D["g"] = [A(1, 1) for _ in range(8)]; D["gn"] = [g.data for g in D["g"]]; x.set_tensor("x", io["x"]); x.set_tensor("m", io["m"])
                for i in range(8): x.set_tensor(f"g{i}", D["g"][i])
            if bound: blocks.append(src)
        S["blocks"] = blocks; s.keep.append((io, part, per)); return S
    def reset(s):
        s.n, s.level = 0, 0; s.am[:] = 0
        for st in s.st: st["k"].data[:] = 0; st["v"].data[:] = 0
        if s.draft: s.draft.reset()
    def warm(s):
        """the first use of every NPU request is slow (0.5 s per batch size in total): get it over with"""
        s.run([0]); s.check([0] * 4); s.check([0] * 8)
        if s.draft: s.commit(1); s.draft.guess(0, lambda i, v: (int(i[0]), None), lambda c: False)
        s.reset()
    def windows(s, pos, T):
        """cache sizes (sliding, global) for the next T tokens. They only grow until reset(), and growing copies the caches over: a chunk is stored in one size only."""
        W = ((s.P0, s.P0), (s.PS, s.PS), (s.PS, s.PF)); lv = max(s.level, next(i for i, (_, P) in enumerate(W) if pos + T <= P or i == 2)); old, new = W[s.level], W[lv]
        if lv != s.level:
            for v, l in enumerate(LAYERS):
                f = l % 6 == 5
                if old[f] != new[f] and pos:
                    for a, b in zip(s.kv[v][old[f]], s.kv[v][new[f]]): n = min(pos, old[f]); b.data[:, :n] = a.data[:, :n]
            s.level = lv
        return new
    def par(s, fn, n):
        if n == 1: return fn(0, 1)
        c = -(-n // 4); list(s.pool.map(lambda a: fn(a, min(n, a + c)), range(0, n, c)))
    def scale_buf(s, r, K):
        """fixed scale buffer for a request's K expert slots: copying 9 KB per expert is cheaper than binding two more tensors"""
        b = s.alloc((K, 2, H)); s.keep.append(b); [r.set_tensor(f"{n}{i}.s", ov.Tensor(b.data[i, j].reshape(H, 1), shared_memory=True)) for i in range(K) for j, n in enumerate("UD")]; return ptr(b.data)
    def bind(s, r, buf, l, ex):
        """point expert slots 0.. of a request at experts ex (int32) of layer l"""
        LIB.put_scales(s.scales_at[l], ptr(ex), len(ex), buf); E = s.et[l]; st = r.set_tensor
        for (u, d), e in zip(SLOTS, ex.tolist()): a, b = E[e]; st(u, a); st(d, b)
    def experts_chunk(s, S, l, n):
        """group (token, expert) pairs by expert, M tokens per slot, 8 slots per call, two calls in flight"""
        ids, ws, acc = S["ids"][:n].ravel(), S["ws"][:n].ravel(), S["acc"]; acc[:n] = 0; o = np.argsort(ids, kind="stable"); tok, w, e = (o // 8).astype(np.int32), ws[o].copy(), ids[o]
        cut = np.flatnonzero(np.r_[True, e[1:] != e[:-1], True]); tasks = [(int(e[a]), i, min(i + M, b)) for a, b in zip(cut[:-1], cut[1:]) for i in range(a, b, M)]; tasks.sort(key=lambda t: t[1] - t[2])
        X = ptr(S["io"]["x"]); fly = []
        def finish():
            (r, _, _, ys), ts = fly.pop(0); r.wait(); [LIB.scatter(ys[i], ptr(tok) + 4 * a, ptr(w) + 4 * a, b - a, ptr(acc)) for i, (_, a, b) in enumerate(ts)]
        for j, k in enumerate(range(0, len(tasks), 8)):
            if len(fly) == 2: finish()
            u = s.split[j & 1]; ts = tasks[k:k + 8]
            for i, (_, a, b) in enumerate(ts): LIB.gather(X, ptr(tok) + 4 * a, b - a, u[2][i])
            s.bind(u[0], u[1], l, np.array([q[0] for q in ts], np.int32))
            u[0].start_async(); fly.append((u, ts))
        while fly: finish()
        LIB.to_half(ptr(acc), ptr(S["io"]["m"]), n * H); s.time["calls"] = s.time.get("calls", 0) + -(-len(tasks) // 8)
    def bind_one(s, D, ex, ws):
        """one token: experts still in place from the previous token of this visit keep their slot"""
        at = D["at"]; free = [i for i, e in enumerate(at) if e not in ex]; new = np.full(8, -1, np.int32); E, st = s.et[D["l"]], D["x"].set_tensor; g = D["gn"]
        for e, w in zip(ex, ws):
            if e in at: i = at.index(e)
            else: i = free.pop(); new[i] = e; at[i] = e; a, b = E[e]; st(SLOTS[i][0], a); st(SLOTS[i][1], b)
            g[i][0, 0] = w
        LIB.put_scales(s.scales_at[D["l"]], ptr(new), 8, D["buf"])
    def bind_few(s, S, D, n):
        """a few tokens: every distinct expert runs once on all of them, in one call up to 40 experts. Returns the call"""
        T, ex, g = S["T"], s.ex, ptr(s.gw); u = LIB.plan(ptr(S["ids"]), ptr(S["ws"]), n, ptr(ex), g); out = ptr(D["o"]["m"])
        def one(a, p):
            K = next(k for k in KS if k >= p); r, gb, m, buf, _ = S["K"][K]; s.bind(r, buf, D["l"], ex[a:a + p]); LIB.put_gates(g + a * 32, p, K, T, gb); return r, m
        r, m = one(0, min(u, 40))
        def run():
            r.infer(); ctypes.memmove(out, m, n * H * 2)
            if u > 40: r2, m2 = one(40, u - 40); r2.infer(); LIB.sum16(out, m2, n * H)
        return run
    def forward(s, toks, want_logits=True, raw=False):
        """append tokens (1, or up to CHUNK) and return the logits of the last one (raw: fp16, before the soft cap)"""
        s.run(toks); s.commit(len(toks))
        if not want_logits: return None
        t = time.perf_counter(); s.hx.data[0] = s.feat[-1, 3]; s.head.infer(); s.time["head"] += time.perf_counter() - t; return s.logits.data[0] if raw else np.tanh(s.logits.data[0].astype(np.float32) / 30) * 30
    def check(s, toks):
        """run up to 8 tokens without keeping them; returns their raw logits. commit(k) then keeps the first k."""
        s.run(toks); t = time.perf_counter(); r, x, y = s.head8[0]; x[:len(toks)] = s.feat[:, 3]; r.infer(); s.time["head"] += time.perf_counter() - t; return y[:len(toks)]
    def output(s, x): r, hx, y = s.head8[1]; hx[:] = x; r.infer(); return y     # output layer for the draft model
    def run(s, toks):
        n = len(toks); T = next(T for T in (1, *FEW, CHUNK) if n <= T); S = s.stage[T]; pos, tm, pc = s.n, s.time, time.perf_counter; t0 = pc(); assert pos + n <= s.PF + 1, "context full"
        LIB.prep_reset(); win = s.windows(pos, T); s.now = (S, n, win); few = T in FEW
        if few: s.am0 = s.am.copy()
        for f in (False, True): LIB.fill_mask(ptr(S["mask"][(f, win[f])].data), pos, T, win[f], 1 << 30 if f else 1024, NEG16)
        s.par(lambda a, b: [LIB.fill_bias(ptr(S["E"][(l, win[l % 6 == 5])].data), ptr(s.rp[l]), pos, T, win[l % 6 == 5]) for l in range(a, b)], 24)
        h, hn = S["hid"][0]; h[:n] = s.emb[toks]; [LIB.normalize(ptr(h) + 4 * H * t, ptr(hn) + 4 * H * t) for t in range(n)]; ids, ws = ptr(S["ids"]), ptr(S["ws"]); t = pc(); tm["host"] += t - t0
        for v, D in enumerate(S["v"]):
            V, o = D["V"], D["o"]
            if v in TAPS: S["feat"][:n, TAPS[v]] = D["src"][:n]
            LIB.pre_attn_few(V, n); t1 = pc()
            if n <= 8: LIB.prep_start(V, 3, 4, n)                            # while the NPU works: the message half of this visit's routing gate
            D["reqs"][win[D["f"]]].infer(); t2 = pc(); LIB.attn_conv(V, T, n); LIB.route_few(V, n, ids, ws)
            if not few: s.keep_kv(v, D, win[D["f"]], pos, n)
            if T == 1:
                if s.trace is not None: s.trace.append(S["ids"][0].copy())
                s.bind_one(D, S["ids"][0].tolist(), S["ws"][0].tolist())
            elif few: call = s.bind_few(S, D, n)
            t3 = pc()
            if n <= 8 and 17 < v < 41 and v != 29: LIB.prep_start(S["v"][v + 1]["V"], 0, 3, n)      # the next visit's gates; visits 18 and 30 start a pass, their messages are not ready yet
            if T == 1: D["x"].infer()
            elif few: call()
            else: s.experts_chunk(S, D["l"], n)
            t4 = pc(); LIB.mlp_conv(V, T, n); t5 = pc(); tm["host"] += (t1 - t) + (t3 - t2) + (t5 - t4); tm["attn"] += t2 - t1; tm["experts"] += t4 - t3; t = t5
        tm["steps"] += 1; st = np.stack([b[1][:n] for b in S["blocks"]] + [S["hid"][48][1][:n]], 1); a = st @ s.oq[0] / 48; a = np.exp(a - a.max(1, keepdims=True)); a /= a.sum(1, keepdims=True); y = np.einsum("tb,tbh->th", a, st, optimize=True)
        S["feat"][:n, 3] = y / np.sqrt((y * y).mean(1, keepdims=True) + 1e-6) * s.on.ravel(); s.feat = S["feat"][:n]; tm["host"] += pc() - t
    def keep_kv(s, v, D, P, pos, k):
        o, (K, Vc) = D["o"], s.kv[v][P]; LIB.kv_put(ptr(K.data), ptr(o["k_new"]), P, pos, k); LIB.kv_put(ptr(Vc.data), ptr(o["v_new"]), P, pos, k)
        for st, raw in zip(D["st"], ("k_raw", "v_raw")): st[:] = np.concatenate([st, o[raw][:k]])[-3:]
    def mark(s): pass
    def reach(s, p): return s.n if p >= s.n else 0                          # this engine only goes on or starts over
    def rewind(s, p):
        if p != s.n: s.reset()
    def commit(s, k):
        """keep the first k tokens of the last run()"""
        S, n, win = s.now; pos = s.n; t = time.perf_counter()
        if S["T"] in FEW:
            for v, D in enumerate(S["v"]):
                s.keep_kv(v, D, win[D["f"]], pos, k)
                if k < n:                                                    # the convolutions ran past the kept tokens: rebuild their state
                    for j, raw in enumerate(("ar", "m")): s.am[v, j] = np.concatenate([s.am0[v, j], D["o"][raw][:k]])[-3:]
        if s.draft: s.draft.add(S["feat"][:k], pos)
        s.n += k; s.time["host"] += time.perf_counter() - t
    def most(s): return s.PF + 1
    def fit(s, n): pass                                                       # here the caches have their full size from the start
    def prefill(s, toks, raw=False):
        toks = list(toks); out = None
        while toks: n = min(len(toks), CHUNK); out = s.forward(toks[:n], len(toks) == n, raw); toks = toks[n:]
        return out
def attention_scales(get, l):
    """row scales of layer l's attention matrices, in the GPU engine's order: query, gate, distance, key, value, output. Inputs come divided by 16"""
    f = lambda n: get(f"{l}.{n}.s")[:, 0].astype(np.float32); return np.concatenate([16 * f("Wq") * get(f"{l}.qs").ravel(), 16 * f("Wg"), 16 * f("Wr") * get(f"{l}.rs").ravel(), 16 * f("Wk"), 16 * f("Wv"), f("Wo")]).astype(np.float32)
class Draft:
    """The checkpoint's DSpark draft: from the main model's states it guesses the next 7 tokens in one pass, then a small recurrent head links them."""
    P, C, B, K = 1023, 8, 8, 4096                                            # context, states taken in at once, block, tokens the recurrent head chooses from
    def __init__(d, e, path):
        z = np.load(path); d.e = e; d.mix, d.cn, d.w2, d.w2s, d.w2b, d.w2n, d.rnn, d.rb, d.w1 = (np.ascontiguousarray(z[k]) for k in ("mix", "ctx_norm", "w2", "w2_s", "w2_b", "w2_sum", "rnn", "rnn_b", "w1")); d.cand, d.many = np.zeros((d.B - 1, d.K + d.K // 2), np.int32), np.zeros(d.B - 1, np.int32); d.fr = 1e6 ** (-np.arange(64) / 64)
        d.graphs(z); d.reset()
    def graphs(d, z):
        e = d.e; A = lambda *sh: e.alloc(sh); d.T = {}
        for k in z.files:
            if k == "norm" or (k[1] == "." and not k.endswith(".s")):
                a = z[k]
                if a.dtype == np.uint8: s = z[k + ".s"]; t = e.alloc((len(s), 2 * a.size // len(s)), ov.Type.i4); np.copyto(np.asarray(t.data).reshape(-1), a); d.T[k] = t; q = A(*s.shape); q.data[:] = s; d.T[k + ".s"] = q
                else: t = A(*a.shape); t.data[:] = a; d.T[k] = t
        d.kv = [(A(8, d.P, 128), A(8, d.P, 128)) for _ in range(3)]; d.req = {}
        for C, m in ((0, G.draft(d.P)), (d.C, G.draft_context(d.C)), (CHUNK, G.draft_context(CHUNK))):
            r = e.compile(m).create_infer_request(); b = {}
            for p in list(r.model_inputs) + list(r.model_outputs):
                n = p.any_name; t = d.T.get(n) or (d.kv[int(n[1])][n[0] == "V"] if n[0] in "KV" else None)
                if t is None: t = A(*p.shape); b[n] = t.data
                r.set_tensor(n, t)
                if n not in b: d.T.setdefault(n, t)
            d.req[C] = (r, b)
        d.req[0][1]["x"][1:] = z["mask"]
    def reset(d): d.join(); d.n, d.new, d.ctx, d.ahead, d.junk = 0, [], None, None, 0
    job = None
    def join(d):
        if d.job: d.job.result(); d.job = None
    def add(d, feat, pos):
        """states of newly kept tokens; long stretches go to the draft's cache right away"""
        if d.ahead is not None: d.join(); k = len(feat); d.ctx = d.actx[k - 1]; d.n += k; d.junk = max(d.junk, len(d.ahead)) - k; d.ahead = None; return
        d.new.append(feat.copy())
        while sum(map(len, d.new)) > d.C: d.absorb(CHUNK)
    def absorb(d, C):
        f = np.concatenate(d.new); m = min(C, len(f)); d.new = [f[m:]] if len(f) > m else []; d.ctx = d.context(C, f[:m])[-1]; d.n += m; d.junk = max(0, d.junk - m)
    def flush(d):
        d.join()
        while d.new: d.absorb(CHUNK if sum(map(len, d.new)) > d.C else d.C)
    def rewind(d, p, ctx):
        """forget everything after p tokens; what it wrote over is masked (that can only make guesses worse, not answers)"""
        d.flush(); d.ahead = None; d.junk = min(d.P, max(0, d.n - p) + d.junk); d.n = p
        if ctx is not None: d.ctx = ctx
    def save(d, f, p, ctx):
        d.flush(); np.array([d.n - p + d.junk], np.int64).tofile(f); np.asarray(ctx, np.float32).tofile(f)
        for K, V in d.kv: f.write(K.data.tobytes()); f.write(V.data.tobytes())
    def restore(d, f, p):
        junk = int(np.frombuffer(f.read(8), np.int64)[0]); ctx = np.frombuffer(f.read(4 * H), np.float32).copy()
        for a in d.kv:
            for t in a: t.data[:] = np.frombuffer(f.read(t.byte_size), t.data.dtype).reshape(t.data.shape)
        d.n, d.junk = p, min(d.P, max(0, junk)); return ctx
    def start(d, feat):
        """context of tokens that may still be dropped, on another thread while the main model's output layer runs; add() then keeps the first k"""
        d.join(); d.ahead = None
        if not d.new and len(feat) <= d.C: d.ahead = feat; d.job = d.e.pool.submit(lambda: setattr(d, "actx", d.context(d.C, feat)))
    def context(d, C, f):
        """keys and values of these states into the cache at d.n..; returns the 4th mix, which the recurrent head reads"""
        r, b = d.req[C]; m = len(f); x = np.stack([sum(w * f[:, i] for i, w in enumerate(r)) for r in d.mix]); x = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * d.cn[:, None]
        for l in range(3): b[f"ctx{l}"][:m] = x[l]
        d.rope(b, "c", d.n, C); r.infer()
        for l, (K, V) in enumerate(d.kv): LIB.kv_put(ptr(K.data), ptr(b[f"kc{l}"]), d.P, d.n, m); LIB.kv_put(ptr(V.data), ptr(b[f"vc{l}"]), d.P, d.n, m)
        return x[3]
    def rope(d, b, n, pos, T): a = (pos + np.arange(T))[:, None] * d.fr; b[n + ".cos"][:, 0] = np.cos(a); b[n + ".sin"][:, 0] = np.sin(a)
    def block(d, last):
        """final states of the block after token `last`, and a function that waits for their logits"""
        e = d.e; r, b = d.req[0]
        if d.new: d.absorb(d.C)
        b["mask"][0, :d.P] = -1e4; b["mask"][0, :min(d.n, d.P)] = 0; b["mask"][0, (d.n + np.arange(d.junk)) % d.P] = -1e4; d.rope(b, "b", d.n, d.B); b["x"][0] = e.emb[last]; r.infer(); return b["h"].astype(np.float32), lambda: e.output(b["h"])
    def guess(d, last, pick, stop):
        """guess what follows token `last`. pick(ids, values) -> (token, its distribution), or None to end the chain; stop(confidences) -> bool ends the chain early."""
        e, pc = d.e, time.perf_counter; t0 = pc(); h, logits = d.block(last); fixed = h @ d.rnn[:, 512:512 + H].T + d.rnn[:, 512 + H:] @ d.ctx + d.rb; hy = logits(); t1 = pc(); LIB.likely(ptr(hy) + hy.strides[0], hy.strides[0] // 2, ptr(d.w2b), NV, d.B - 1, d.K, ptr(d.cand), ptr(d.many)); st = np.zeros(256, np.float32); out, prev = [], last; ids, val, conf = np.zeros(64, np.int32), np.zeros(64, np.float32), []
        for i in range(1, d.B):
            j = fixed[i] + d.rnn[:, :512] @ np.concatenate([st, d.w1[prev].astype(np.float32)]); g = 1 / (1 + np.exp(-j[:256])); st = (g * st + (1 - g) * np.tanh(j[256:512])).astype(np.float32); lat = np.ascontiguousarray(np.tanh(j[512:]), np.float32)
            LIB.draft_likely(ptr(hy) + i * hy.strides[0], ptr(d.w2), ptr(d.w2s), ptr(d.w2b), ptr(d.w2n), ptr(lat), ptr(d.cand[i - 1]), int(d.many[i - 1]), 64, ptr(ids), ptr(val)); v = np.tanh(val / 30) * 30; p = np.exp(v - v[0]); got = pick(ids.copy(), v)
            if got is None: break
            conf.append(float(p[0] / p.sum())); prev = got[0]; out.append(got)
            if stop(conf): break
        e.time["draft"] = e.time.get("draft", 0) + pc() - t0; e.time["chain"] = e.time.get("chain", 0) + pc() - t1; return out, conf
