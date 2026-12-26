"""The whole model on the laptop's Arc iGPU, the draft model included (draft="npu" puts that one on the NPU). Same interface as runtime.Engine."""
import runtime as R, ctypes, glob, json, os, sys, time, numpy as np, openvino as ov, graphs as G
from runtime import H, NV, LAYERS, TAPS, Draft, NoRoom, ptr, f16; from concurrent.futures import ThreadPoolExecutor; from types import SimpleNamespace
HERE = os.path.dirname(os.path.abspath(__file__)); DRV = os.path.join(os.path.dirname(HERE), "driver"); MT, RR, WIN, MOST = 256, 512, 1280, 32; ESZ = 3981312; RING = 4 * (1024 + H)       # tokens per batch at most, ring of convolution inputs, ring of the sliding-window caches
AO, AZ, WZ = 2144 * 4992, 2144 * 4992 + 576 * 6656, 50015 * 4992      # INT4 with a scale per 48 columns: a layer's rows for query, gate, distance, key, value, then its output rows from AO on; the output layer
START, RESERVE, KVB = 4096, 3 << 30, 2112      # the global layers' caches start with room for this many tokens and grow; memory always left to other programs; bytes per 16 positions of a head's keys or values
class Cap(int): pass                                                         # a cache's size as a kernel argument that grow() changes later; v: the layer visit
def available():
    """bytes that programs can still get without swapping"""
    return next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) * 1024
def library():
    """Intel's OpenCL driver from driver/ (unpacked, not installed), else whatever the system has"""
    os.environ.update(NEOReadDebugKeys="1", ExperimentalEnableDeviceAllocationCache="0")      # else the driver keeps freed blocks for 10 s, and hands large ones out again as small ones: fit() would count memory that is not there
    if os.path.exists(DRV + "/root"):
        icd = glob.glob(DRV + "/root/**/libigdrcl.so", recursive=True)[0]; os.makedirs(DRV + "/icd", exist_ok=True); open(DRV + "/icd/intel.icd", "w").write(icd + "\n"); os.environ["OCL_ICD_VENDORS"] = DRV + "/icd"
        for n in ("libigdgmm.so.12", "libopencl-clang2.so.17", "libigc.so.2", "libigdfcl.so.2"): ctypes.CDLL(glob.glob(DRV + "/root/**/" + n, recursive=True)[0], ctypes.RTLD_GLOBAL)
    L = ctypes.CDLL(HERE + "/libgpu.so"); L.g_msg.restype = ctypes.c_char_p; L.g_alloc.restype = ctypes.c_void_p; L.g_alloc.argtypes = [ctypes.c_size_t, ctypes.c_int]; L.g_init.argtypes = L.g_program.argtypes = [ctypes.c_char_p] * 3; L.g_free.argtypes = [ctypes.c_void_p]; L.g_view.restype = ctypes.c_void_p; L.g_view.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]; L.g_spans.restype = ctypes.POINTER(ctypes.c_uint64); L.g_name.restype = ctypes.c_char_p; L.g_add.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p] + [ctypes.c_long] * 3 + [ctypes.c_int] * 4; L.g_copy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]; L.g_times.argtypes = [ctypes.c_char_p, ctypes.c_int]; L.g_setarg.argtypes = [ctypes.c_int] * 3 + [ctypes.c_int64]; return L
def open_engine(path, ctx_len=4096, gpu=True, **k):
    """the GPU if there is a usable driver for it, else the NPU"""
    if gpu:
        try: return GpuEngine(path, ctx_len, **k)
        except (OSError, RuntimeError) as e: print(f"GPU not available ({str(e)[:200]}), using the NPU", file=sys.stderr)
    k.pop("win", None); return R.Engine(path, min(ctx_len, 8192), **k)
class GpuDraft(Draft):
    """The draft model on the GPU. On the NPU it takes 13 ms instead of 3: between two drafts the NPU's clock falls to half, and tiny jobs do not keep it up"""
    def graphs(d, z):
        """weights and commands. Its keys and values of the main model's tokens are made at the end of every run (e.end), so there is nothing to catch up on"""
        e = d.e; F, h2 = np.float32, f16; D = lambda *a, t=F: e.buf(a, t, False); a_ = lambda x: x.ctypes.data; i = lambda x: ("i", int(x)); loc = lambda n: ("l", 4 * n); wide = 288; W, SC, o, at = {}, {}, 0, 0; blobs, sc = [], []
        for l in range(3):
            for n, cols in (("q", H), ("k", H), ("v", H), ("gt", H), ("up", H), ("dn", 9216), ("o", 3072), ("kc", H), ("vc", H)):
                a, c = z[f"{l}.{n}"], z[f"{l}.{n}.s"]; b = np.empty(a.size, np.uint8); R.LIB.draft_rows(ptr(np.ascontiguousarray(a)), len(c), cols, ptr(b)); W[l, n], SC[l, n] = o, at; o += b.size; at += len(c); blobs.append(b); sc.append(c[:, 0].astype(F))
        w, s = D(o, t=np.uint8), D(at); N = np.concatenate([np.concatenate([z[f"{l}.{n}"].ravel() for n in ("n1", "n2")]) for l in range(3)] + [z["norm"].ravel()] + [np.concatenate([z[f"{l}.{n}"].ravel() for n in ("qn", "kn")]) for l in range(3)] + [z[f"{l}.knc"].ravel() for l in range(3)]).astype(F); n = D(N.size); cn, mix = D(3, H), D(16)
        e.fill([(np.concatenate(blobs), 0, o, w), (np.concatenate(sc), 0, at * 4, s), (N, 0, N.nbytes, n), (np.ascontiguousarray(d.cn[:3], F), 0, 3 * H * 4, cn), (np.ascontiguousarray(d.mix, F), 0, 64, mix)])
        KV = e.buf((3, 2, 8, d.P, 128), h2); d.kv = [tuple(SimpleNamespace(data=KV[l, j], byte_size=KV[l, j].nbytes) for j in (0, 1)) for l in range(3)]; d.x = e.buf((8, H)); d.x[1:] = z["mask"]; d.u = e.buf((8,), np.int32); d.cs, d.cc = e.buf((8, 2, 64)), e.buf((MT, 2, 64)); qh, rh = 7 * H * 4, 7 * H * 4 + 3 * 256 * 4
        X, Y, A, P = e.spare; rows = lambda l, k, cols, x, y, step, count, par=0: e.add("d_rows", (w + W[l, k], s + SC[l, k] * 4, x, y, i(cols), i(step)), count // 4 * 16, 1, 16, 8, par)
        e.end = e.add("d_mix", (a_(e.FE), mix, cn, X, loc(144)), wide, 3, wide)                          # part of every run of the main model
        for l in range(3): rows(l, "kc", H, X + l * MT * H * 2, Y + l * MT * 2048 * 4, 2048, 2048, l > 0)
        e.end = e.add("d_keys", (Y, n + rh, a_(d.cc), a_(KV), a_(e.U)), 48 * 16, 1, 16) + 1; d.first = e.end
        for l in range(3):
            e.add("d_norm", (P, A if l else a_(d.x), n + l * 2 * H * 4, X, i(l > 0), loc(144)), wide, 1, wide); rows(l, "q", H, X, Y, 5120, 5120); e.add("d_qkv", (Y, n + qh + l * 1024, a_(d.cs), X), 40 * 16, 1, 16)
            e.add("d_attn", (X, a_(KV) + l * 16 * d.P * 256, X + 2 * 256 * 128 * 2, a_(d.u), loc(8 * 264)), 8 * 128, 6, 128, 8); rows(l, "o", 3072, X + 2 * 256 * 128 * 2, A, H, H); e.add("d_norm", (P, A, n + (l * 2 + 1) * H * 4, X, i(1), loc(144)), wide, 1, wide)
            rows(l, "gt", H, X, Y, 18432, 18432); e.add("d_act", (Y, X), 72 * 16, 1, 16); rows(l, "dn", 9216, X, A, H, H)
        d.last = e.add("d_norm", (P, A, n + 6 * H * 4, a_(e.XH), i(1), loc(144)), wide, 1, wide) + 1
    def turn(d, a, pos): t = (pos + np.arange(len(a)))[:, None] * d.fr; a[:, 0] = np.cos(t); a[:, 1] = np.sin(t)
    def start(d, feat): pass
    def add(d, feat, pos): k = len(feat); f = feat[-1]; x = d.mix[3] @ f; d.ctx = x / np.sqrt((x * x).mean() + 1e-6) * d.cn[3]; d.n += k; d.junk = max(d.junk, d.e.now) - k
    def block(d, last):
        e = d.e; d.x[0] = e.emb[last]; d.u[:2] = d.n, d.junk; d.turn(d.cs, d.n); t = e.ok(e.L.g_submit(d.first, d.last, 8, e.prof)); o = e.head(0, 8, False); e.ok(e.L.g_wait(t)); return e.XH[:8].astype(np.float32) * 16, lambda: (e.ok(e.L.g_wait(o)), e.LG[:, :NV])[1]      # the chain's fixed part is computed while the GPU does the output layer
class GpuEngine(R.Engine):
    BATCH, T1, COST, DRAFT, WIDE = MT, .043, (1, 1.26, 1.48, 1.67, 1.82, 1.93, 2.12, 2.22), .24, {9: 2.75, 12: 3.05, 16: 3.33, 24: 4.1, 32: 4.8}      # exp/pmu/m35_cost.py; WIDE: larger batches, for repeated text
    FAR = (1, 1, 1, 4, 9000), (2, 2, 2, 8, 7000), (3, 4, 4, 8, 2200), (5, 39, 8, 8, 2000), (40, MT, 8, 8, 9000)      # tokens from, to; tokens per group, its threads; from which position (exp/pmu/c_long_test.py)
    def __init__(s, path, ctx_len=4096, verbose=True, draft=True, opts="", win=WIN, grab=False):
        """ctx_len: the most tokens a conversation can have; memory for them is taken as it grows (17 KB per token).
        win: positions the sliding-window caches keep. The model looks back 1,024; the rest is how far rewind() can go back"""
        t0 = time.time(); s.L = library(); s.PF = (ctx_len + 15 & ~15) - 1; s.win = win + 15 & ~15; s.n = s.hi = s.base = 0; s.marks = {}; s.tag = None; s.time = dict(gpu=0., host=0., head=0., steps=0); s.trace = s.draft = None; s.grab = grab; s.prof = 0; s.pool = ThreadPoolExecutor(1)
        o = f"-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DMT={MT} -DRR={RR} -DFLOOR=8192 -DNVR={NV + 2} {opts}"; src = open(HERE + "/gpu.cl").read(); import hashlib; s.tag = tag = hashlib.sha1((o + src).encode()).hexdigest()[:12]
        s.src, s.o, s.blob, s.main = src, o, f"{path}/blobs/gpu_{tag}", 0; s.ok(s.L.g_init(src.encode(), o.encode(), (s.blob + ".bin").encode()))
        if draft == "npu": s.core = ov.Core(); s.core.set_property({"CACHE_DIR": os.path.join(path, "blobs")}); s.ctx = s.core.get_default_context("NPU")
        s.draft_table = np.load(path + "/draft.npz") if draft and os.path.exists(path + "/draft.npz") else None; s.load(path); t1 = time.time(); s.build(); s.reset(); kind = {"gpu": GpuDraft, "npu": Draft}.get(draft, GpuDraft); s.draft = kind(s, path + "/draft.npz") if s.draft_table else None; s.finals()
        if verbose: print(f"weights {t1-t0:.1f}s, graphs+buffers {time.time()-t1:.1f}s", file=sys.stderr)
    def ok(s, r):
        if r < 0: raise RuntimeError(s.L.g_msg().decode()[:3000])
        return r
    def buf(s, shape, t=np.float32, host=True):
        n = int(np.prod(shape)) * np.dtype(t).itemsize; p = s.L.g_alloc(n + 4095 & ~4095, int(host)); assert p, s.L.g_msg().decode()
        return np.ctypeslib.as_array((ctypes.c_uint8 * n).from_address(p)).view(t).reshape(shape) if host else p
    def fill(s, jobs):
        """(file or array, offset, bytes, GPU address): weights go through a small shared buffer into GPU-only memory, which the GPU reads about 20% faster"""
        N = 8 * ESZ; free = [s.buf((N,), np.uint8) for _ in range(8)]; parts = [(f, o + k, min(N, n - k), to + k) for f, o, n, to in jobs for k in range(0, n, N)]
        def one(j):
            f, o, n, to = j; b = free.pop()
            if isinstance(f, str) and f.endswith("experts.bin"): t = np.empty(n, np.uint8); s.read(f, o, n, t); R.LIB.pack_experts(ptr(t), ptr(b), n // ESZ)
            elif isinstance(f, str): s.read(f, o, n, b)
            else: b[:n] = f.reshape(-1).view(np.uint8)[o:o + n]
            s.ok(s.L.g_copy(to, b.ctypes.data, n)); free.append(b)
        list(ThreadPoolExecutor(8).map(one, parts))
        for b in free: s.free(b.ctypes.data)
    def load(s, path):
        s.idx = json.load(open(path + "/rest.json")); exp = json.load(open(path + "/experts.json"))["layers"]; z = np.load(path + "/scales.npz"); s.emb = np.memmap(path + "/rest.bin", f16, "r", offset=s.idx["emb"][0], shape=tuple(s.idx["emb"][2])); raw = np.memmap(path + "/rest.bin", np.uint8, "r"); s.w = {}
        def get(k): o, d, sh = s.idx[k]; n = int(np.prod(sh)); return raw[o:o + n * np.dtype(d).itemsize].view(d).reshape(sh)
        D = lambda n: s.buf((n,), np.uint8, False)
        # Order matters: the kernel has few 2 MB pages to give, short reads are 10-14% faster from them, and whoever asks first gets them. So first what every token reads,
        # then the experts of the layers that run three times
        small = {n: [D(n) for _ in range(k)] for n, k in (((1240 * H + 16384) * 2, 24), (54400 * 4, 25))}; s.AW = [D(AZ) for _ in range(24)]; s.WU = D(WZ); s.EW = [None] * 24
        for l in sorted(range(24), key=lambda l: not 6 <= l < 18): s.EW[l] = D(128 * ESZ)
        ES = np.stack([z["up"][..., 0], z["down"][..., 0]], 2).astype(f16); FB = np.zeros((25, 54400), np.float32); HB = np.zeros((24, 1240 * H + 16384), f16)
        f4 = path + "/int4.bin"
        if not os.path.exists(f4):                                           # plain rounding, until convert_int4.py has made the better one
            print("models/i4cw/int4.bin is missing: using plain rounding, which is less accurate. python src/convert_int4.py makes it (about 15 minutes)", file=sys.stderr); f4 = path + "/int4_plain.bin"
            if not os.path.exists(f4):
                with open(f4 + ".new", "wb") as f:
                    def pack(w, c, cols, lanes=False): o = np.empty(len(w) // 4 * (2 * cols + cols // 12 * 2), np.uint8); w = np.ascontiguousarray(w); R.LIB.int4_rows(ptr(w), ptr(c), len(w), cols, int(lanes), ptr(o)); f.write(o.data)
                    for l in range(24): c = R.attention_scales(get, l); pack(np.concatenate([np.asarray(get(f"{l}.{n}")).reshape(-1, H) for n in ("Wq", "Wg", "Wr", "Wk", "Wv")]), c[:8576].copy(), H, True); pack(np.asarray(get(f"{l}.Wo")).reshape(H, 3072), c[8576:].copy(), 3072)
                    w = np.zeros((NV + 2, H), np.int8); w[:NV] = get("Wu"); c = np.zeros(NV + 2, np.float32); c[:NV] = get("Wu.s")[:, 0] * 16; pack(w, c, H)
                os.replace(f4 + ".new", f4)
        jobs = [(path + "/experts.bin", exp[l]["offset"], 128 * ESZ, s.EW[l]) for l in range(24)]
        jobs += [(f4, l * AZ, AZ, s.AW[l]) for l in range(24)] + [(f4, 24 * AZ, WZ, s.WU)]
        for l in range(24):
            full, loop = l % 6 == 5, 6 <= l < 18
            for k, o in dict(in_norm=0, attn_q=3 * H, mlp_q=6 * H, mlp_norm=7 * H, attn_conv=8 * H, mlp_conv=12 * H, k_conv=20 * H, v_conv=20 * H + 4096, gate_bias=20 * H + 8192, **(dict(msg_q=16 * H) if loop else {})).items(): a = get(f"{l}.{k}"); FB[l, o:o + a.size] = a.ravel()
            h = HB[l]; h[:24 * H] = get(f"{l}.sink").ravel(); h[88 * H:216 * H] = get(f"{l}.gate").ravel(); h[1240 * H:] = get(f"{l}.proj")[:, ::-1].ravel()
            if full: h[24 * H:56 * H] = get(f"{l}.k_dyn").ravel(); h[56 * H:88 * H] = get(f"{l}.v_dyn").ravel()
            if loop: h[216 * H:728 * H] = get(f"{l}.down").ravel(); h[728 * H:1240 * H] = np.stack([get(f"{l}.forget"), get(f"{l}.gain")], 1).reshape(4, 2, H // 16, 16, 64).transpose(0, 1, 2, 4, 3).ravel()
        FB[24, :H] = get("out_q").ravel(); FB[24, H:2 * H] = get("out_norm").ravel()
        def put(a): p = small[a.nbytes].pop(0) if small.get(a.nbytes) else D(a.nbytes); jobs.append((a, 0, a.nbytes, p)); return p
        s.ES, s.FB, s.HB = ([put(x) for x in a] for a in (ES, FB, HB)); s.fill(jobs)
    def build(s):
        s.big = s.ok(s.L.g_program(s.src.encode(), (s.o + " -DBIG -cl-intel-256-GRF-per-thread").encode(), (s.blob + "b.bin").encode())); s.L.g_use(s.main)      # for more than 8 tokens: half the threads, twice the registers each
        F, h2 = np.float32, f16; D = lambda *a, t=F: s.buf(a, t, False); a_ = lambda x: x.ctypes.data; HS, HN, ID, WT = D(49, MT, H), D(49, MT, H), D(MT, 8, t=np.int32), D(MT, 8); s.cap = min(START, s.PF + 1); s.uses = {}; s.IN, s.XH, s.LG = s.buf((MT, H), h2), s.buf((MT, H), h2), s.buf((MOST, NV + 2), h2); s.U, s.UL = s.buf((8,), np.int32), s.buf((8,), np.int32); s.FE = s.buf((MT, 4, H))    # U: tokens, position, guess, first token to read; UL: the same for the output layer
        XI = D(3, MT, 2496, t=np.int8); ZI = D(MT * 8, 1216, t=np.int8); X, Y, SK, Q, B, O, AY, PART, XE, ZE, YE, P, GX, GS, GZ, RO, ZO = D(3, MT, H, t=h2), D(MT, 8576), D(MT, 88), D(MT, 3072, t=h2), D(MT, 24, 1056), D(MT, 3072, t=h2), D(MT, H), D(MT, H), D(MT, H + 64, t=np.int8), D(MT * 8, 1152, t=h2), D(MT * 8, H), D(400 + MT * 8 + 1024, t=np.int32), D(4, MT, 2, H), D(4, MT, 2), D(4, MT, 64), D(MT, 128), D(64, 1152, t=h2)
        PS = D(MT, 24, 2176); U = a_(s.U); s.first = s.L.g_count(); s.vis = []; s.kv = []; rings = D(48, RR, RING, t=np.uint8); s.PAST = s.buf((48 * 3 * RING,), np.uint8); keep = []; own = {}; wide = 18 * 16
        def I4(*v): a = np.array((*v, 0, 0, 0, 0)[:4], np.int32); keep.append(a); return ("4", a_(a))
        def add(name, args, gx, gy, lx, per=1, par=0, lo=1, hi=MT):
            args = [x if isinstance(x, tuple) else ("p", x) for x in args]; v = np.array([x[1] for x in args], np.uint64); c = s.ok(s.L.g_add(name.encode(), "".join(x[0] for x in args).encode(), a_(v), gx, gy, lx, per, par, lo, hi))
            for j, (k, x) in enumerate(args):                                # remembers who uses a cache that can grow, and its size
                w = (x.v, "cap") if isinstance(x, Cap) else own.get(x) if k == "p" else None
                if w: s.uses.setdefault(w, []).append((c, j))
            return c
        def each(name, *a, most=MT):                                         # one kernel per batch size up to 8: small ones start faster
            for n, lo, hi in ((1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4), (6, 5, 6), (8, 7, 8)): add(f"{name}_{n}", *a, lo=lo, hi=hi)
            if most > 8: add(name, *a, lo=9)
        s.each = each; i = lambda x: ("i", x if isinstance(x, Cap) else int(x) % (1 << 64)); loc = lambda n: ("l", 4 * n); add("start", (a_(s.IN), HS, HN, loc(18 * 16)), wide, 1, wide)
        def past(p, n):
            """p seen past the GPU cache. Weights are read once per batch, so in the cache they only push out what the next kernels need: their code and the states"""
            assert n >= 4 << 20, "the driver takes small blocks from a pool, and a view of one shows the start of the pool"; v = s.L.g_view(p, n, 1); assert v, s.L.g_msg().decode(); return ("m", v)
        plan, bl = [], []                                                    # per visit: which earlier states it reads
        for v, l in enumerate(LAYERS):
            src = v
            if v == 6: first = list(bl)
            if v in (18, 30): bank = (bl[2], v); src, bl = 6, list(first)
            plan.append((I4(*bl), I4(len(bl), src, *(bank if 18 <= v < 42 else (0, 0)))))
            if l % 6 == 0: bl.append(src)
        for v, l in enumerate(LAYERS):
            full, bound, loop = l % 6 == 5, l % 6 == 0, 18 <= v < 42; multi = full or loop; blk, cfg = plan[v]; cap = s.win
            FB, HB, ES = s.FB[l], s.HB[l], s.ES[l]; AW, HV, EV = past(s.AW[l], AZ), past(HB, (1240 * H + 16384) * 2), past(s.EW[l], 128 * ESZ)
            if full: cap = Cap(s.cap); cap.v = v
            KR = rings + v * RR * RING; VR, AR, MR = KR + RR * 2048, KR + RR * 4096, KR + RR * (4096 + 2 * H); KC, VC = s.cache(cap, host=not full), s.cache(cap, host=not full)
            if full: own[KC], own[VC] = (v, "K"), (v, "V")
            s.kv.append((KC, VC, cap, full))
            def two(name, A, B, few, args, *shape, par=0): return add(name, (A, *args), *shape, 1, par, 1, few), add(name, (B, *args), *shape, 1, par, few + 1, MT)      # few tokens: past the cache; many share the weights: through it
            def gates(i0, n):
                if loop: add("gate_down", (HV, GX, GS, GZ, i(i0), i(n)), 64 * 16, n, 16, 1, 0, 1, 4); add("gate_down", (HB, GX, GS, GZ, i(i0), i(n)), 64 * 16, n, 16, 1, 0, 5, 8); s.L.g_use(s.big); add("gate_down4", (HB, GX, GS, GZ, i(i0), i(n)), 16 * 16, n, 16, 4, 0, 9, MT); s.L.g_use(s.main); add("gate_up", (HV, GX, GZ, i(i0), i(n)), 144 * 16, n, 16, 1, 0, 1, 4); add("gate_up", (HB, GX, GZ, i(i0), i(n)), 144 * 16, n, 16, 1, 0, 5, 8); s.L.g_use(s.big); add("gate_up4", (HB, GX, GZ, i(i0), i(n)), 144 * 16, n, 16, 4, 0, 9, MT); s.L.g_use(s.main); add("gate_norm", (FB, GX, XI, X, XE, i(i0), i(n), i(full), loc(18 * 16 + H)), wide, n, wide)
            def fetch(what, n, v, par): add("fetch", (HN, s.FB[LAYERS[v]], HB, KC, VC, U, *plan[v], i(cap), i(what), P), n * 16, 1, 16, par=par)      # small data for the next kernels, while a big one runs
            if v == 0: fetch(0, 34, 0, 1); add("wipe", (ZE, P), 9 * 16, 8, 16, par=1, hi=8)
            c = add("pre", (HN, FB, XI, X, GX, GS, blk, cfg, i(full), i(loop), loc(18 * 16)), wide, 3 if multi else 1, wide); gates(0, 3)
            fetch(1, 132, v, 0); each("rows4", (AW, XI, Y, U, i(multi)), 2144 * 16, 1, 16, 8, 1, most=8); s.L.g_use(s.big); add("rows4m", (AW, XI, Y, U, i(multi)), 2144 * 16, 1, 16, 8, 1, lo=9); s.L.g_use(s.main); two("rows16", HV, HB, 4, (X, SK), (88 if full else 24) * 16, 1, 16, par=1)
            if s.grab:                                                       # for convert_int4.py: the inputs of the big matrices
                if v == 0: s.seen = {p: s.buf((48, MT, n), h2) for p, n in (("q", H), ("k", H), ("v", H), ("o", 3072))}
                for k, p in enumerate("qkv"): add("grab", (X + k * multi * MT * H * 2, a_(s.seen[p][v]), i(H)), H // 8, 1, 16)
            add("qkv", (Y, SK, FB, HB, Q, KR, VR, KC, VC, B, U, i(full), i(cap)), 136 * 16, 1, 16); s.L.g_use(s.big); a = (Q, KC, VC, B, SK, Y, O, U, i(full), i(cap)); near = lambda lo, hi: add("attn1", (*a, loc(16 * 400)), 16 * 16, 8, 16 * 16, 1, 0, lo, hi) if hi < 40 else add("attn4", (*a, loc(768)), 4 * 16, 8, 4 * 16, 4, 0, lo, hi)
            if not full: near(1, 39); near(40, MT)
            for lo, hi, n, th, at in s.FAR if full else ():                  # the global layers from position `at` on: threads share what they read, and the strands are added up afterwards
                s.L.g_where(near(lo, hi), 0, at); s.L.g_where(add(f"attnf_{n}", (Q, KC, VC, B, PS, U, i(full), i(cap), loc(2048)), 16 * 16 * th, 8, 16 * th, n, 0, lo, hi), at, 1 << 30); s.L.g_where(add("attn_sum", (PS, SK, Y, O), 24 * 16, 1, 16, 1, 0, lo, hi), at, 1 << 30)
            s.L.g_use(s.main)
            if s.grab: add("grab", (O, a_(s.seen["o"][v]), i(3072)), 3072 // 8, 1, 16)
            each("out4", (AW, O, AY, U), H // 4 * 16, 1, 16, 8)
            add("route", (HS, HN, FB, AY, AR, PART, X, XE, GX, GS, U, blk, cfg, i(bound), i(loop), loc(18 * 16 + H)), wide, 1, wide); gates(3, 1); two("router", HV, HB, 4, (X, RO), 128 * 16, 1, 16); add("pick", (RO, FB, ID, WT, P, U), 16, 1, 16); add("plan", (ID, P, U, loc(4)), 64, 0, 64, lo=2, hi=8); add("plan_many", (ID, P, U, loc(272)), 512, 0, 512, lo=9, hi=64); add("plan_many", (ID, P, U, loc(272)), 1024, 0, 1024, lo=65)
            if v < 47: fetch(0, 34, v + 1, 0)
            two_ = (ZO, ZE) if v & 1 else (ZE, ZO); add("experts1", (EV, ES, XE, *two_, YE, P), 1024 * 16, 0, 16, 1, v < 47, 1, 1)
            for n, a, b in ((2, 2, 2), (4, 3, 4), (8, 5, 8)): add(f"experts{n}", (EV, ES, XE, *two_, ZI, YE, P, i(v + 1), U, ID), 1024 * 16, 0, 16, 1, v < 47, a, b)
            s.L.g_use(s.big); add("upm", (s.EW[l], ES, XE, ZE, P), 512 * 16, 0, 16, 1, v < 47, 9); s.L.g_use(s.main); add("act", (ZE, ZI), 8 * 16, 1, 16, lo=9); s.L.g_use(s.big); add("downm", (s.EW[l], ES, ZI, YE, P), 512 * 16, 0, 16, lo=9); s.L.g_use(s.main)
            e = add("merge", (YE, WT, FB, MR, PART, HS, HN, U, i(v + 1), loc(18 * 16)), wide, 1, wide); s.vis.append((c, e + 1))
        t = {b: a for a, b in TAPS.items()}; s.end = add("finish", (HS, HN, s.FB[24], a_(s.FE), a_(s.XH), I4(*bl), I4(len(bl), 48), I4(t[0], t[1], t[2]), loc(18 * 16)), wide, 1, wide) + 1; s.keep = add("keep", (rings, a_(s.PAST), i(0), i(0)), 48 * 3 * RING // 4, 1, 256); s.add, s.spare, s.view = add, (X, Y, AY, PART), past
    def cache(s, cap, used=0, host=False):
        """keys or values of 8 heads for `cap` positions, set to zero (g_alloc does that for GPU-only memory): the driver hands out used memory as it is, and what happens to be a NaN there would spread"""
        a = s.buf((8, cap // 16, KVB), np.uint8, host)
        if host: a[:] = 0
        return a.ctypes.data if host else a
    def free(s, p): s.L.g_free(p)
    def fit(s, n):
        """room for n tokens in the caches of the global layers (the others are rings of a fixed size). They grow by at least an eighth, so that copying stays rare, one layer
        visit at a time, so that little is there twice. If one of them gets no memory, the larger ones stay and nothing is lost. They only shrink when memory is short"""
        top = s.PF + 1; assert n <= top, "context full"; n = max(n, s.n); up = lambda x, k: min(top, max(START, x + k - 1 & -k)); want = up(n + n // 8 + 2048, 4096)
        if n <= s.cap and (s.cap - want < 32768 or available() > 2 * RESERVE): return
        full = [v for v, x in enumerate(s.kv) if x[3]]; need = lambda c: s.cap * KVB + sum(max(0, c - s.kv[v][2]) * KVB for v in full)      # one visit has its old caches beside the new ones
        if n > s.cap:
            free = available() - RESERVE
            if need(want) > free: want = up(n, 1024)
            if need(want) > free: raise NoRoom(f"not enough memory for {n} tokens of context: that takes another {need(want) / 1e9:.1f} GB, and {max(0, free) / 1e9:.1f} GB are free beyond the {RESERVE >> 30} GB kept for other programs")
        try:
            for v in full:
                if s.kv[v][2] < want or n <= s.cap: s.move(v, want)
        except (AssertionError, RuntimeError) as e:
            if min(s.kv[v][2] for v in full) < n: raise NoRoom(f"not enough memory for {n} tokens of context ({e})") from None
        finally: s.cap = min(s.kv[v][2] for v in full)
    def most(s):
        """tokens a conversation can have with the memory there is now"""
        return max(s.cap, min(s.PF + 1, s.cap + int(max(0, available() - RESERVE - s.cap * KVB) / (KVB * sum(x[3] for x in s.kv))) & ~1023))
    def move(s, v, cap):
        """visit v's keys and values into caches for `cap` positions"""
        K, V, c, full = s.kv[v]; used = s.n + 15 & ~15; new = []
        def use(K, V, cap):
            for k, kind, x in (("K", "p", K), ("V", "p", V), ("cap", "i", cap)):
                for cmd, j in s.uses[v, k]: s.ok(s.L.g_setarg(cmd, j, ord(kind), x))
        try:
            for old in (K, V):
                new.append(s.cache(cap, used))
                for h in range(8 if used else 0): s.copy(new[-1] + h * (cap // 16) * KVB, old + h * (c // 16) * KVB, used // 16 * KVB)
            use(*new, cap)
        except BaseException:                                                # as if nothing had happened
            use(K, V, c)
            for p in new: s.free(p)
            raise
        s.kv[v] = (*new, cap, full); s.free(K); s.free(V)
    def finals(s):
        """the output layer"""
        a_ = lambda x: x.ctypes.data; s.out = s.L.g_count(); s.each("log4", (s.view(s.WU, WZ), a_(s.XH), a_(s.LG), a_(s.UL)), WZ // 4992 * 16, 1, 16, 8, most=8)
    def head(s, first, n, wait=True):
        """logits of n of the last run's final states, from `first` on. Queued behind the run, so it need not have finished"""
        s.UL[0], s.UL[3] = n, first; t = s.ok(s.L.g_submit(s.out, s.out + 6, n, s.prof)); return s.ok(s.L.g_wait(t)) if wait else t
    def reset(s):
        s.n = s.hi = s.base = 0; s.marks = {}
        if s.draft: s.draft.reset()
    # Going back and saving. The caches are indexed by position, so an earlier position is still there until its slot is reused: never for the global layers,
    # after `win` positions for the sliding ones, after RR for the convolution inputs. mark() keeps the 3 convolution inputs a restart needs.
    def copy(s, to, a, n): s.ok(s.L.g_copy(to, a, n))
    def mark(s):
        if s.n and s.n not in s.marks:
            s.past(s.n, 0); a = s.PAST.copy()
            if s.draft: s.draft.flush()
            s.marks = {q: m for q, m in s.marks.items() if s.held(q)}; s.marks[s.n] = a, s.draft and s.draft.ctx      # 2 MB each: only those that can still be used
    def past(s, p, back):
        """the convolution inputs of the 3 tokens before position p into PAST, or back from there"""
        for j, x in ((2, p), (3, back)): s.ok(s.L.g_setarg(s.keep, j, ord("i"), x))
        s.ok(s.L.g_wait(s.ok(s.L.g_submit(s.keep, s.keep + 1, 1, 0))))
    def held(s, q): return q == s.n or (q >= s.base and max(0, q - 1023) >= s.hi - s.win)      # is everything a continuation after q tokens reads still there?
    def reach(s, p):
        """the latest position up to p that rewind() can go to"""
        ok = s.held; near = min(p, s.n)
        if near and (near == s.n or (s.hi - near <= RR - 3 and ok(near))): return near
        return max((q for q in s.marks if q <= p and ok(q)), default=0)
    def rewind(s, p):
        if p == s.n: return
        if p == 0: return s.reset()
        m = s.marks.get(p)
        if m: s.PAST[:] = m[0]; s.past(p, 1)
        s.marks = {q: v for q, v in s.marks.items() if q <= p}; s.n = p
        if s.draft: s.draft.rewind(p, m and m[1])
    def pieces(s, p):
        """(address, bytes) of everything the first p tokens left in the caches that a continuation reads"""
        for K, V, cap, full in s.kv:
            a, b = 0 if full else max(0, p - 1023) // 16, (p + 15) // 16; c = cap // 16; runs = [(a, b)] if a // c == (b - 1) // c else [(a, b // c * c), (b // c * c, b)]
            for X in (K, V):
                for h in range(8):
                    for u, v in runs:
                        if v > u: yield X + (h * c + u % c) * KVB, (v - u) * KVB
    def size(s, p): return s.PAST.nbytes + sum(n for _, n in s.pieces(p)) + (sum(t.byte_size for a in s.draft.kv for t in a) + 4 * H + 8 if s.draft else 0)      # bytes that save() writes
    def save(s, f, p):
        """the state after p tokens (a marked position) into an open file"""
        a, ctx = s.marks[p]; f.write(a.data); b = np.empty(1 << 26, np.uint8); o = 0
        for q, n in s.pieces(p):
            for k in range(0, n, len(b)):
                m = min(len(b), n - k)
                if o + m > len(b): f.write(b[:o].data); o = 0
                s.copy(b.ctypes.data + o, q + k, m); o += m
        f.write(b[:o].data)
        if s.draft: s.draft.save(f, p, ctx)
    def restore(s, f, p, n=0):
        """the state after p tokens from an open file, with room for a conversation of n"""
        s.reset(); s.fit(max(p, n) + 1); a = np.empty(s.PAST.nbytes, np.uint8); full = lambda b: f.readinto(b.data) == b.nbytes or (_ for _ in ()).throw(OSError("saved state is cut short")); full(a); b = np.empty(1 << 26, np.uint8)
        for q, n in s.pieces(p):
            for k in range(0, n, len(b)): m = min(len(b), n - k); full(b[:m]); s.copy(q + k, b.ctypes.data, m)
        ctx = s.draft.restore(f, p) if s.draft else None; s.marks[p] = a, ctx; s.hi = s.base = p; s.n = p + 1; s.rewind(p)
    def warm(s):
        s.run([0]); s.check([0] * 8); s.forward([0])
        if s.draft: s.draft.guess(0, lambda i, v: (int(i[0]), None), lambda c: False)
        s.reset()
    def forward(s, toks, want_logits=True, raw=False):
        t = s.start(toks); h = s.head(len(toks) - 1, 1, False) if want_logits else None; s.finish(t, len(toks)); s.commit(len(toks))
        if not want_logits: return None
        s.ok(s.L.g_wait(h)); y = s.LG[0, :NV]; return y if raw else np.tanh(y.astype(np.float32) / 30) * 30
    def output(s, x, n=8):
        if x is not None: s.XH[:n] = x / 16
        s.head(0, n); return s.LG[:, :NV]
    def check(s, toks):
        t = s.start(toks); n = len(toks); h = s.head(0, min(n, 8), False); s.finish(t, n)
        if s.draft: s.draft.start(s.feat)                                    # an NPU draft works while the GPU does the output layer
        s.ok(s.L.g_wait(h))
        for i in range(8, n, 8): s.UL[2] = i; s.head(i, min(n - i, 8))       # the output layer takes 8 at a time
        s.UL[2] = 0; return s.LG[:n, :NV]
    def start(s, toks, upto=None):
        n = len(toks); assert n <= MT and s.n + n <= s.PF + 1, "context full"; s.n + n <= s.cap or s.fit(s.n + n); s.hi = max(s.hi, s.n + n); s.IN[:n] = s.emb[toks]; s.U[:2] = n, s.n; s.turn(n); s.L.g_at(s.n); s.at = time.perf_counter(); return s.ok(s.L.g_submit(s.first, s.end if upto is None else s.vis[upto][1], n, s.prof))
    def turn(s, n):
        if isinstance(s.draft, GpuDraft): s.draft.turn(s.draft.cc[:n], s.n)
    def finish(s, t, n): s.ok(s.L.g_wait(t)); s.feat = s.FE[:n] if isinstance(s.draft, GpuDraft) else s.FE[:n].copy(); s.now = n; s.time["gpu"] += time.perf_counter() - s.at; s.time["steps"] += 1
    def run(s, toks, upto=None): s.finish(s.start(toks, upto), len(toks))
    def commit(s, k):
        """keep the first k tokens of the last run(); the caches are indexed by position, so the rest is simply overwritten later"""
        if s.draft: s.draft.add(s.feat[:k], s.n)
        s.n += k
    def prefill(s, toks, raw=False):
        toks = list(toks); out = None; s.fit(s.n + len(toks))
        while toks: n = min(len(toks), MT); out = s.forward(toks[:n], len(toks) == n, raw); toks = toks[n:]
        return out
    def times(s): b = ctypes.create_string_buffer(4096); s.L.g_times(b, 4096); return {k: float(v) for k, v in (x.split() for x in b.value.decode().splitlines())}
