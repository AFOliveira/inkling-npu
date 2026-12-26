# attention kernels alone, one global layer visit, versions in turns. args: versions,.. tokens,.. positions,.. [rounds] [check]
# a version is NAME or NAME@dev (caches in GPU-only memory). Its folder may hold iso.py: cmds(add, bufs, kind) and pack_v(values [n][16][128] int8) -> bytes [n][2048]
import ctypes, types, importlib, sys; sys.path.insert(0, D); import c_long_lib as LB; importlib.reload(LB); t00 = pc()
vs, bs, ps = args[0].split(","), list(map(int, args[1].split(","))), list(map(int, args[2].split(","))); R = int(args[3]) if len(args) > 3 else 5; CHECK = len(args) > 4; L = base.L; TM = max(bs); cap = (max(ps) + TM + 16 + 1023) // 1024 * 1024; nb = cap // 16; mine = []
def al(n, host=0): p = L.g_alloc(n + 4095 & ~4095, host); assert p, L.g_msg().decode(); mine.append(p); return p
host = lambda n, t: np.ctypeslib.as_array((ctypes.c_uint8 * n).from_address(al(n, 1))).view(t)
r = np.random.default_rng(1); U = host(4096, np.int32); up = lambda a: (lambda p: (L.g_copy(p, a.ctypes.data, a.nbytes), p)[1])(al(a.nbytes))
q = np.zeros((TM * 24, 256), np.int8); q[:, :128] = np.clip(r.standard_normal((TM * 24, 128)) * 40, -127, 127); q[:, 128:192] = np.full((TM * 24, 16), .035, np.float32).view(np.int8)
q = np.ascontiguousarray(q); B0 = np.ascontiguousarray((r.standard_normal((TM * 24, 1056)) * .5).astype(np.float32)); B0[:, 1040:] = 0; SK0 = r.standard_normal((TM, 88)).astype(np.float32); Y0 = np.ascontiguousarray(r.standard_normal((TM, 8576)).astype(np.float32)); Q, B, SK, Y, O = up(q), up(B0), up(SK0), up(Y0), host(TM * 6144, np.float16)
NB = 512; kv = np.clip(r.standard_normal((NB, 2, 16, 128)) * 40, -127, 127).astype(np.int8); ks = (r.random((NB, 2, 16)) * .02 + .02).astype(np.float32)      # NB different blocks, repeated
pk = np.zeros((NB, 2112), np.uint8); pk[:, :2048] = kv[:, 0].reshape(NB, 16, 32, 4).transpose(0, 2, 1, 3).reshape(NB, 2048).view(np.uint8); pk[:, 2048:] = np.ascontiguousarray(ks[:, 0]).view(np.uint8).reshape(NB, 64)
old_v = lambda v: v.reshape(-1, 16, 4, 32).transpose(0, 2, 1, 3).reshape(-1, 2048)
class Ver: pass
stores = {}
def store(kind, packer, key):
    if (kind, key) in stores: return stores[kind, key]
    out = []
    for w, src in ((0, pk), (1, None)):
        if w: src = np.zeros((NB, 2112), np.uint8); src[:, :2048] = np.ascontiguousarray(packer(kv[:, 1])).view(np.uint8); src[:, 2048:] = np.ascontiguousarray(ks[:, 1]).view(np.uint8).reshape(NB, 64)
        p = al(8 * nb * 2112, 0 if kind == "dev" else 1); big = np.tile(src, (8, 1)).copy(); n = 8 * nb
        for o in range(0, n, len(big)): m = min(len(big), n - o); L.g_copy(p + o * 2112, big.ctypes.data, m * 2112)
        out.append(p)
    stores[kind, key] = out; return out
V = {}
for name in vs:
    v, _, kind = name.partition("@"); d = ROOT + "/src" if v == "src" else f"{D}/v/{v}"; src = open(d + "/gpu.cl").read(); m = types.ModuleType("iso"); iso = rd(d + "/iso.py"); exec(iso, m.__dict__); e = Ver(); e.n0 = L.g_count(); pr = {}
    def prog(big, v=v):
        c, o, f = LB.job(v, big); assert os.path.exists(f), f"{v}: compile first with c_long_lib.py"; return base.ok(L.g_program(c, o, f.encode()))
    KC, VC = store(kind, getattr(m, "pack_v", old_v), hashlib.sha1(getattr(m, "pack_v", old_v).__code__.co_code + repr(getattr(m, "pack_v", old_v).__code__.co_consts).encode()).hexdigest())
    def add(kernel, a, gx, gy, lx, per=1, par=0, lo=1, hi=256, big=1):
        if big not in pr: pr[big] = prog(big)
        L.g_use(pr[big]); a = [x if isinstance(x, tuple) else ("p", x) for x in a]; k = np.array([x[1] for x in a], np.uint64); base.ok(L.g_add(kernel.encode(), "".join(x[0] for x in a).encode(), k.ctypes.data, gx, gy, lx, per, par, lo, hi))
    a = (Q, KC, VC, B, SK, Y, O.ctypes.data, U.ctypes.data, ("i", 1), ("i", cap)); e.al = al
    if hasattr(m, "cmds"): m.cmds(add, a, al)
    else: add("attn1", (*a, ("l", 25600)), 256, 8, 256, hi=39); add("attn4", (*a, ("l", 3072)), 64, 8, 64, 4, lo=40)
    e.n1 = L.g_count(); V[name] = e
L.g_use(base.main); print(f'ready after {pc()-t00:.1f} s')
def waiting(t):
    import threading; th = threading.Thread(target=L.g_wait, args=(t,), daemon=True); th.start(); th.join(8)
    if th.is_alive(): print("a kernel hangs: bench stopped"); time.sleep(.2); os._exit(9)
def go(e, T, p): U[:2] = T, p; t = base.ok(L.g_submit(e.n0, e.n1, T, 1)); waiting(t); sp = L.g_spans(); k = [c for c in range(e.n0, e.n1) if sp[2 * c]]; return (max(sp[2 * c + 1] for c in k) - min(sp[2 * c] for c in k)) / 1e6
for T in bs:
    for p in ps:
        W = {n: [] for n in vs}
        for i in range(R + 1):
            for n in vs[::1 if i % 2 else -1]: W[n].append(go(V[n], T, p))
        print(f"T={T:3d} at {p:6d}: " + "   ".join(f"{n} {np.median(W[n][1:]):.3f} ms ({2*8*2112*(p//16+1)/np.median(W[n][1:])/1e6:.0f})" for n in vs) + f"   {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz", flush=True)
if CHECK:
    p = ps[0]; ref = {}
    for n in vs:
        go(V[n], TM, p); y = O[:TM * 3072].copy().reshape(TM, 3072); ref[n] = y; bad = 0; assert np.isfinite(y).all(), n + " gives NaN"
        for T in sorted({1, 2, 3, 4, 5, 7, 8, 16, 33, 64, TM}):
            if T > TM: continue
            for t0 in range(0, min(TM, 2 * T), T):
                k = min(T, TM - t0); L.g_copy(Q, q[t0 * 24:].ctypes.data, k * 6144); L.g_copy(B, B0[t0 * 24:].ctypes.data, k * 24 * 4224); L.g_copy(SK, SK0[t0:].ctypes.data, k * 352); L.g_copy(Y, Y0[t0:].ctypes.data, k * 34304); go(V[n], k, p + t0); same = np.array_equal(O[:k * 3072].reshape(k, 3072), y[t0:t0 + k]); bad += not same
                if not same: print(f"  {n}: T={k} from token {t0} differs from T={TM}: {np.abs(O[:k * 3072].reshape(k, 3072).astype(np.float32) - y[t0:t0 + k]).max():.4f}")
        L.g_copy(Q, q.ctypes.data, q.nbytes); L.g_copy(B, B0.ctypes.data, B0.nbytes); L.g_copy(SK, SK0.ctypes.data, SK0.nbytes); L.g_copy(Y, Y0.ctypes.data, Y0.nbytes)
        d = np.abs(ref[n].astype(np.float32) - ref[vs[0]]); print(f"  {n}: {'identical between batch sizes' if not bad else str(bad) + ' DIFFERENT'}; against {vs[0]}: largest difference {d.max():.5f}, typical {d.mean():.6f} of {np.abs(ref[vs[0]].astype(np.float32)).mean():.4f}")
for e in V.values(): L.g_drop(e.n0, e.n1)
for p in mine: L.g_free(p)
