# versions in turns at several context lengths (timing only: the caches hold random but plausible values). args: versions,.. batches,.. positions,.. [rounds]
vs, bs, ps = args[0].split(","), list(map(int, args[1].split(","))), list(map(int, args[2].split(","))); L = base.L; q = (ids * 3)[:256]
def valid(e):
    if getattr(e, "filled", 0): return
    r = np.random.default_rng(0)
    for K, V, cap, full in e.kv:
        for X, sc in ((K, .05), (V, .024)):
            b = r.integers(-127, 128, (64, 2112), np.int8); b[:, 2048:] = np.full((64, 16), sc, np.float32).view(np.int8); b = np.tile(b, (8 * (cap // 16) // 64 + 1, 1))[:8 * (cap // 16)]; L.g_copy(X, b.ctypes.data, b.nbytes)
    e.filled = 1
for T in bs:
    for p in ps:
        W, A = {v: [] for v in vs}, {v: [] for v in vs}
        for r in range(int(args[3]) if len(args) > 3 else (8 if T <= 8 else 3)):
            for v in vs[::1 if r % 2 else -1]:
                e = load(v); valid(e); e.reset(); e.n = p; e.run(q[:T]); t = pc(); e.run(q[:T]); W[v].append(pc() - t); e.prof = 1; e.run(q[:T]); e.prof = 0; sp = L.g_spans(); m = sp[2 * e.end - 1]; e.head(0, 1); assert np.isfinite(e.LG[0, :1000]).all(), 'NaN'
                A[v].append(sum(sp[2 * c + 1] - sp[2 * c] for c in range(e.first, e.end) if m - 4e9 < sp[2 * c] < sp[2 * c + 1] <= m and L.g_name(c).startswith(b"attn")) / 1e6)
        print(f"T={T:3d} at {p:5d}: " + "   ".join(f"{v} {np.median(W[v])*1e3:.1f} ms (attention {np.median(A[v]):.1f})" for v in vs), flush=True)
