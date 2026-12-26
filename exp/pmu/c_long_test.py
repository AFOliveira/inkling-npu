# whole steps of versions in turns at far positions; all share the same big caches (random but valid values: only times count). args: versions,.. tokens,.. positions,.. [rounds]
# NAME~near / NAME~far: near or far kernels at every position; NAME@dev: caches of the global layers in GPU-only memory
import ctypes; from types import SimpleNamespace; exec(open("exp/pmu/c_long_patch.py").read()); L = base.L; vs, bs, ps = args[0].split(","), list(map(int, args[1].split(","))), list(map(int, args[2].split(","))); R = int(args[3]) if len(args) > 3 else 4; q = (ids * 3)[:256]; r = np.random.default_rng(0)
PF = max(12287, (max(ps) + 256 + 1023) // 1024 * 1024 - 1); E, pool = {}, {}; blk = [r.integers(-127, 128, (2048, 2112), np.int8) for _ in "kv"]; mem0 = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1048576
for b, sc in zip(blk, (.05, .024)): b[:, 2048:] = np.full((2048, 16), sc, np.float32).view(np.int8)
def big(i, dev):
    if (i, dev) not in pool:
        n = 8 * ((PF + 1) // 16); p = L.g_alloc(n * 2112, 0 if dev else 1); assert p, L.g_msg().decode(); pool[i, dev] = p
        for o in range(0, n, 2048): L.g_copy(p + o * 2112, blk[i & 1].ctypes.data, min(2048, n - o) * 2112)
    return pool[i, dev]
def engine(v):
    "like load() in lab.py, but without building an engine that is not needed"
    d = ROOT + "/src" if v == "src" else f"{D}/v/{v}"; pick = lambda f: d + "/" + f if os.path.exists(d + "/" + f) else ROOT + "/src/" + f; src, py = open(pick("gpu.cl")).read(), pick("gpu.py"); key = hashlib.sha1((src + open(py).read() + rd(d + "/opts")).encode()).hexdigest()[:12]
    sp = importlib.util.spec_from_file_location("gpu_" + key, py); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); e = copy.copy(base); e.__class__ = m.GpuEngine; o = f"-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DMT={m.MT} -DRR={m.RR} -DFLOOR=8192 -DNVR=200060 {rd(d + '/opts')}"; e.src, e.o, e.blob = src, o, f"{D}/out/k_{key}"; e.main = e.ok(e.L.g_program(src.encode(), o.encode(), f"{D}/out/k_{key}.bin".encode())); return e, m.GpuEngine
def make(name):
    v, _, how = name.partition("~"); v, _, dev = v.partition("@"); e, cls = engine(v); e.PF = PF; e.own = []; k = [0]; sh = (8, (PF + 1) // 16, 2112)
    if how: e.FAR = tuple((*x[:4], (1 << 30) if how == "near" else 0) for x in cls.FAR)
    def track(shape, t=np.float32, host=True):
        if isinstance(shape, tuple) and shape == sh: k[0] += 1; return SimpleNamespace(ctypes=SimpleNamespace(data=big(k[0] - 1, bool(dev))))
        x = cls.buf(e, shape, t, host); e.own.append(x.ctypes.data if host else x); return x
    e.buf = track; n0 = L.g_count(); e.build(); getattr(e, "finals", lambda: 0)(); e.reset(); e.cmds = (n0, L.g_count())
    for K, V, cap, full in e.kv:
        if not full:
            for X, b in zip((K, V), blk): L.g_copy(X, b.ctypes.data, 8 * (cap // 16) * 2112)
    return e
def run(e, p, T): e.n = p; t = pc(); e.run(q[:T]); return (pc() - t) * 1e3
def att(e, p, T): e.prof = 1; run(e, p, T); e.prof = 0; sp = L.g_spans(); return sum(sp[2 * c + 1] - sp[2 * c] for c in range(e.first, e.end) if sp[2 * c] and L.g_name(c).startswith(b"att")) / 1e6
try:
    for n in vs: E[n] = make(n)
    for T in bs:
        for p in ps:
            W = {n: [] for n in vs}; A = {n: [] for n in vs}
            for i in range(R + 1):
                for n in vs[::1 if i % 2 else -1]: W[n].append(run(E[n], p, T))
            for i in range(3):
                for n in vs: A[n].append(att(E[n], p, T))
            for n in vs: E[n].head(0, 1); assert np.isfinite(E[n].LG[0, :1000]).all(), n + ": NaN"
            print(f"T={T:3d} at {p:6d}: " + "   ".join(f"{n} {np.median(W[n][1:]):.1f} ms (attention {np.median(A[n]):.1f})" for n in vs) + f"   {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz", flush=True)
finally:
    for e in E.values(): L.g_drop(*e.cmds); [L.PLACES.pop(c, 0) for c in range(*e.cmds)]; [L.g_free(p) for p in e.own]
    [L.g_free(p) for p in pool.values()]
