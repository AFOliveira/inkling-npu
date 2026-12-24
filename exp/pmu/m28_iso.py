# `up` and `down` of several versions alone, on fixed lists of experts (the same for all): 1 token = 8 experts, 8 tokens = 28 experts and 64 pairs. args: versions
L = base.L; rng = np.random.default_rng(3); LY = [6, 9, 11, 0, 2, 20, 22, 14]; ct = __import__("ctypes"); H2 = 2304; host = lambda n, t: np.ctypeslib.as_array((ct.c_uint8 * n).from_address(L.g_alloc(n + 4095 & ~4095, 1))).view(t)
XE = L.g_alloc(64 * H2 * 2, 0); ZE = L.g_alloc(512 * 1152 * 2, 0); YE = L.g_alloc(512 * H2 * 4, 0); r = rng.standard_normal(64 * H2).astype(np.float16) / 16; r = np.ascontiguousarray(r); L.g_copy(XE, r.ctypes.data, r.nbytes); PS = {}
TS = ((1, 8), (8, 28), (64, 74)); args = [a for a in args if a[0] != '@'] if not [a for a in args if a[0] == '@'] else (globals().__setitem__('TS', tuple(t for t in TS if '@%d' % t[0] in args)), [a for a in args if a[0] != '@'])[1]
for T, ne in TS:
    for l in LY:
        p = host(4096, np.int32); ids_ = rng.choice(128, ne, replace=False); ids_.sort(); own = np.concatenate([np.arange(ne), rng.integers(0, ne, 8 * T - ne)]); own.sort(); p[0] = ne; perm = rng.permutation(8 * T)
        for u in range(ne): w = np.flatnonzero(own == u); p[8 + 3 * u:11 + 3 * u] = ids_[u], w[0], len(w)
        p[400:400 + 8 * T] = perm; PS[T, l] = p
C = {}
for v in args:
    f = f"{D}/v/{v}/" if v != "src" else "src/"; s = open(f + "gpu.cl").read(); o = f"-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DMT=64 -DRR=128 -DFLOOR=8192 -DNVR=200060 {rd(f + 'opts')}"; assert L.g_program(s.encode(), o.encode(), f"{D}/out/iso_{hashlib.sha1((o + s).encode()).hexdigest()[:10]}.bin".encode()) >= 0, L.g_msg().decode()[:1500]
    th = int((rd(f + "threads") or "1024")); C[v] = {}
    for (T, l), p in PS.items():
        W = L.g_view(base.EW[l], 128 * 3981312, 1) if T < 9 or "_u" in v else base.EW[l]; kd = b"mpppp" if T < 9 or "_u" in v else b"ppppp"; k = []
        if T == 1 and "q_f" in v: x = np.array([W, base.ES[l], XE, ZE, YE, p.ctypes.data], np.uint64); k = [L.g_add(b"both1", b"mppppp", x.ctypes.data, th * 16, 1, 16, 1, 0, 1, 64)] * 2; assert k[0] >= 0, L.g_msg(); C[v][T, l] = k; continue
        for n, a, b in (("up", XE, ZE), ("down", ZE, YE)): x = np.array([W, base.ES[l], a, b, p.ctypes.data], np.uint64); n = n + "1" if T == 1 and f"void {n}1(" in s else n + "m" if T > 8 and f"void {n}m(" in s else n; k.append(L.g_add(n.encode(), kd, x.ctypes.data, th * 16, 1, 16, 1, 0, 1, 64)); assert k[-1] >= 0, L.g_msg()
        C[v][T, l] = k
R = {v: {} for v in args}
for i in range(14):
    for v in (args if i % 2 else args[::-1]):
        for (T, l), k in C[v].items(): p = PS[T, l]; p[1] = p[2] = 0; p[64:72] = 0 if T == 1 else p[64:72]; L.g_run(k[0], k[1] + 1, 1, 1); sp = L.g_spans(); i > 1 and R[v].setdefault(T, []).append([(sp[2 * c + 1] - sp[2 * c]) / 1e3 for c in k])
for v in args: print(f"{v:14s} " + "   ".join(f"T={T}: up {a:.0f} us {ne * 2.654208e3 / a:.1f} GB/s, down {b:.0f} us {ne * 1.327104e3 / b:.1f} GB/s" for T, ne in TS for a, b in [np.median(np.array(R[v][T]), 0)]))
